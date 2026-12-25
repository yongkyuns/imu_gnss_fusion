//! Host-qualified two-state colored rear-axle residual model. The original
//! navigation state is unchanged; its covariance is the marginal of a joint
//! 23-coordinate correction, including the residual-state cross covariance.
use super::nhc_geometry::{ForwardSample, ForwardTrend, GyroWindow, RateHistory};
use super::*;
use crate::navigation::dense::{DenseEstimate, validate_covariance};
use crate::navigation::geodetic::skew;

const AUGMENTED_DIM: usize = 23;
const AUGMENTED_COLUMNS: usize = FACTOR_COLUMNS + 6;
const OU_COLUMNS: usize = 29;

/// Physical stationary standard deviations (m/s) and decay times (s) of
/// lateral and vertical rear-point velocities. The filter's configured NHC
/// spectral density represents only the independent white remainder.
#[derive(Clone, Copy, Debug)]
pub struct GaussMarkovNhcConfig {
    pub stationary_std_mps: [f32; 2],
    pub correlation_time_s: [f32; 2],
    /// Use preceding disjoint gyro samples to linearize rear-distance sensitivity.
    pub independent_distance_sensitivity: bool,
    /// Linearize mounting at the prior estimate of physical rear motion.
    pub conditional_mount_sensitivity: bool,
    /// Transport the colored residual error with the mounting-roll chart reset.
    pub transport_residual_error: bool,
    /// Transport velocity error with the ECEF attitude chart reset.
    pub transport_velocity_error: bool,
    /// Couple transverse residual error to corrected forward speed and mounting.
    pub transport_mount_speed_error: bool,
    /// Fit the rate over statistically supported prediction-only history.
    pub historical_rate_fit: bool,
    /// Prefer a statistically qualified fixed-order rate fit.
    pub stable_rate_fit: bool,
    /// Use a continuous inertially propagated longitudinal speed regressor.
    pub physical_speed_forecast: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct GaussMarkovNhcSnapshot {
    pub epoch_s: f64,
    pub residual_mps: [f32; 2],
    /// Original 21 navigation errors, then lateral and vertical residuals.
    pub covariance: Matrix<AUGMENTED_DIM, AUGMENTED_DIM>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GaussMarkovState {
    config: GaussMarkovNhcConfig,
    mean: [f32; 2],
    cross: Matrix<21, 2>,
    covariance: Matrix<2, 2>,
    gyro_window: GyroWindow,
    rate_history: RateHistory,
    forward_reference: Option<f32>,
    forward_trend: Option<ForwardTrend>,
    forward_active: bool,
}

/// Exact end and integrated OU innovations share two independent noise
/// columns. This retains correlation between the NHC aperture and the end
/// residual state even when the NHC is sampled sparsely.
#[derive(Clone, Copy, Debug)]
struct OuAperture {
    phi: f32,
    integral: f32,
    end_std: f32,
    integral_shared_std: f32,
    integral_independent_std: f32,
}

impl OuAperture {
    fn new(dt: f32, stationary_std: f32, tau: f32) -> Self {
        let tau = f64::from(tau);
        let sigma = f64::from(stationary_std);
        let x = f64::from(dt) / tau;
        let one_minus_phi = -(-x).exp_m1();
        let end_variance = sigma * sigma * -(-2. * x).exp_m1();
        let cross = sigma * sigma * tau * one_minus_phi * one_minus_phi;
        // Integral of (1 - exp(-u))² du from zero to x. The series avoids
        // subtracting almost equal O(x) terms at typical 100 Hz apertures.
        let integral_kernel = if x < 0.05 {
            x.powi(3)
                * (1. / 3. - x / 4. + 7. * x * x / 60. - x.powi(3) / 24. + 31. * x.powi(4) / 2520.)
        } else {
            x - 2. * one_minus_phi - 0.5 * (-2. * x).exp_m1()
        };
        let integral_variance = 2. * sigma * sigma * tau.powi(2) * integral_kernel;
        let end_std = end_variance.sqrt();
        let shared = cross / end_std;
        Self {
            phi: (-x).exp() as f32,
            integral: (tau * one_minus_phi) as f32,
            end_std: end_std as f32,
            integral_shared_std: shared as f32,
            // Mathematically nonnegative; clamp only roundoff in the scalar
            // conditional variance, not the joint posterior covariance.
            integral_independent_std: (integral_variance - shared * shared).max(0.).sqrt() as f32,
        }
    }
}

impl GaussMarkovState {
    fn new(config: GaussMarkovNhcConfig) -> Result<Self, FilterError> {
        if !config
            .stationary_std_mps
            .iter()
            .chain(&config.correlation_time_s)
            .all(|x| x.is_finite() && *x > 0.)
        {
            return Err(FilterError::InvalidObservation);
        }
        let covariance = Matrix::from_diagonal(config.stationary_std_mps.map(|s| s * s));
        if !covariance.iter().all(|v| v.is_finite()) {
            return Err(FilterError::InvalidObservation);
        }
        Ok(Self {
            config,
            mean: [0.; 2],
            cross: Matrix::zeros(),
            covariance,
            gyro_window: GyroWindow::default(),
            rate_history: RateHistory::default(),
            forward_reference: None,
            forward_trend: None,
            forward_active: false,
        })
    }

    pub(super) fn record_gyro(
        &mut self,
        input: ImuInput,
        dt: f32,
        scheduled: bool,
        measured_dt: f32,
        receiver_observed: bool,
        motion: (&NominalState, &NominalState, &Matrix<6, 6>),
    ) {
        if self.config.independent_distance_sensitivity || self.config.conditional_mount_sensitivity
        {
            self.gyro_window
                .record(input, dt, scheduled, measured_dt, receiver_observed);
        }
        if (self.config.historical_rate_fit || self.config.physical_speed_forecast)
            && (self.config.independent_distance_sensitivity
                || self.config.conditional_mount_sensitivity)
        {
            let forward = if self.config.physical_speed_forecast {
                let (start, predicted, white) = motion;
                let acceleration = (forward_speed(predicted) - forward_speed(start)) / dt;
                let c_cs = start.q_cs.matrix();
                let velocity = start.car_attitude().inverse() * start.v_e;
                let gyro = skew(velocity.as_vector()) * c_cs;
                let row = Matrix::<1, 6>::from_fn(|_, j| {
                    if j < 3 {
                        c_cs[(0, j)]
                    } else {
                        gyro[(0, j - 3)]
                    }
                });
                let factor = row * *white;
                ForwardSample {
                    acceleration,
                    intensity: factor.iter().map(|x| x.powi(2)).sum(),
                }
            } else {
                ForwardSample::default()
            };
            self.rate_history.record(
                input,
                dt,
                scheduled,
                measured_dt,
                receiver_observed,
                forward,
            );
            if dt != measured_dt {
                self.forward_trend = None;
            }
        }
    }

    fn reference_at(&self, start: &NominalState, predicted: &NominalState, dt: f32) -> f32 {
        let speed = self
            .forward_reference
            .unwrap_or_else(|| forward_speed(start));
        let reference = speed
            + self
                .forward_trend
                .and_then(|trend| trend.integral(dt))
                .unwrap_or_else(|| forward_speed(predicted) - forward_speed(start));
        if reference.is_finite() {
            reference
        } else {
            forward_speed(predicted)
        }
    }

    pub(super) fn advance_forward_reference(
        &mut self,
        start: &NominalState,
        predicted: &NominalState,
        dt: f32,
    ) {
        if self.config.physical_speed_forecast {
            self.forward_reference = Some(self.reference_at(start, predicted, dt));
            self.forward_trend = self.forward_trend.and_then(|trend| trend.advance(dt));
        }
    }

    fn apertures(&self, dt: f32) -> [OuAperture; 2] {
        core::array::from_fn(|i| {
            OuAperture::new(
                dt,
                self.config.stationary_std_mps[i],
                self.config.correlation_time_s[i],
            )
        })
    }

    fn joint(&self, navigation: &DenseCovariance) -> DenseCovariance<AUGMENTED_DIM> {
        DenseCovariance(Matrix::from_fn(|i, j| match (i < 21, j < 21) {
            (true, true) => navigation.0[(i, j)],
            (true, false) => self.cross[(i, j - 21)],
            (false, true) => self.cross[(j, i - 21)],
            (false, false) => self.covariance[(i - 21, j - 21)],
        }))
    }

    pub(super) fn forecast(self, prediction: &Prediction) -> Result<Self, FilterError> {
        let ou = self.apertures(prediction.dt);
        let cross = prediction.transition() * self.cross;
        let cross = Matrix::<21, 2>::from_fn(|i, j| cross[(i, j)] * ou[j].phi);
        let covariance = Matrix::<2, 2>::from_fn(|i, j| {
            (ou[i].phi * ou[j].phi) * self.covariance[(i, j)]
                + if i == j { ou[i].end_std.powi(2) } else { 0. }
        });
        let mean: [f32; 2] = core::array::from_fn(|i| ou[i].phi * self.mean[i]);
        if !cross
            .iter()
            .chain(covariance.iter())
            .chain(mean.iter())
            .all(|v| v.is_finite())
        {
            return Err(NumericalError::NonFinite.into());
        }
        Ok(Self {
            mean,
            cross,
            covariance,
            ..self
        })
    }
}

fn forward_speed(state: &NominalState) -> f32 {
    (state.car_attitude().inverse() * state.v_e).x
}

#[derive(Clone, Copy)]
struct MountSpeedChart<'a> {
    before: f32,
    after: f32,
    derivative_state: Option<&'a NominalState>,
}

/// Columns describing the 21-coordinate production model are copied into
/// the augmented common-noise layout. The original six IMU columns follow
/// the 23 prior coordinates; four OU columns precede the other process and
/// observation columns. Both models therefore use exactly the same shared IMU
/// and receiver likelihoods.
fn augmented_column(column: usize) -> usize {
    if column < 21 {
        column
    } else if column < 27 {
        column + 2
    } else {
        column + 6
    }
}

struct AugmentedConditioner<'a> {
    inner: DenseConditioner<'a, AUGMENTED_COLUMNS, AUGMENTED_DIM, 33>,
    prior_mean: [f32; 2],
    ou: [OuAperture; 2],
    nav_columns: usize,
    rear_distance_sensitivity: Option<[f32; 2]>,
    rear_mount_sensitivity: Option<Matrix<2, 3>>,
}

/// Roll rotates the transverse residuals; pitch/yaw mix longitudinal motion
/// into the same residuals. Retract the error relative to that motion and
/// express its covariance back in physical car-axis additive errors.
fn transport_residual(
    prior_mean: [f32; 2],
    delta: &Vector<23>,
    covariance: &mut Matrix<23, 23>,
    speed_chart: Option<MountSpeedChart>,
) -> Result<[f32; 2], FilterError> {
    let mount_delta = Vector::from_array([delta[15], delta[16], delta[17]]);
    if speed_chart.is_none()
        && mount_delta.iter().all(|&x| x == 0.)
        && delta[21] == 0.
        && delta[22] == 0.
    {
        return Ok(prior_mean);
    }
    let roll = mount_delta[0];
    let (s, c) = roll.sin_cos();
    let rotation = Matrix::from_rows([[c, -s], [s, c]]);
    let mean = Vector::from_array(prior_mean);
    let tangent = |v: &Vector<2>| Vector::from_array([-v[1], v[0]]);
    let speed_map = |speed: f32| Matrix::from_rows([[0., 0., speed], [0., -speed, 0.]]);
    let (before, after) = speed_chart.map_or((Matrix::zeros(), Matrix::zeros()), |chart| {
        (speed_map(chart.before), speed_map(chart.after))
    });
    let invariant_delta =
        Vector::from_array([delta[21], delta[22]]) - tangent(&mean) * roll - before * mount_delta;
    let corrected = rotation * (mean + invariant_delta) + after * mount_delta;

    // The conditioner has already reset the SO(3) chart. Recover the old
    // roll-error component in terms of the reset mounting coordinates.
    let inverse = stack_algebra::robotics::left_jacobian(&mount_delta)
        .try_partial_piv_lu()
        .map_err(|_| NumericalError::Singular)?
        .inverse();
    let roll_coupling = rotation * tangent(&invariant_delta);
    let coupling = (Matrix::<2, 3>::from_fn(|i, j| if j == 0 { roll_coupling[i] } else { 0. })
        + after
        - rotation * before)
        * inverse;
    let mut speed_derivative = Vector::<21>::zeros();
    if let Some(after) = speed_chart.and_then(|chart| chart.derivative_state) {
        let c_ce = after.car_attitude().inverse().matrix();
        let velocity = c_ce * *after.v_e.as_vector();
        let attitude = c_ce * skew(after.v_e.as_vector());
        let mounting = -skew(&velocity);
        for axis in 0..3 {
            speed_derivative[3 + axis] = c_ce[(0, axis)];
            speed_derivative[6 + axis] = attitude[(0, axis)];
            speed_derivative[15 + axis] = mounting[(0, axis)];
        }
    }
    let speed_coupling = speed_map(1.) * mount_delta;
    let rows = Matrix::<2, 23>::from_fn(|i, j| match j {
        15..=17 => coupling[(i, j - 15)] + speed_coupling[i] * speed_derivative[j],
        21..=22 => rotation[(i, j - 21)],
        _ => speed_coupling[i] * speed_derivative[j],
    });
    transport_rows(covariance, 21, &rows);
    Ok(corrected.into_array())
}

/// Velocity and attitude share a rotational gauge when only body-frame
/// velocity is observed. Retract their errors using the same rotation, then
/// return the covariance in the additive physical velocity coordinates.
fn transport_velocity(
    state: &NominalState,
    delta: &mut Vector<23>,
    covariance: &mut Matrix<23, 23>,
) -> Result<(), FilterError> {
    let angle = Vector::from_array([delta[6], delta[7], delta[8]]);
    let correction = Vector::from_array([delta[3], delta[4], delta[5]]);
    if angle.iter().chain(correction.iter()).all(|&x| x == 0.) {
        return Ok(());
    }
    let rotation = Rotation::<Ecef, Ecef>::from_rotation_vector(Vector3::from_vector(angle))
        .ok_or(ModelError::InvalidState)?
        .matrix();
    let inverse = stack_algebra::robotics::left_jacobian(&angle)
        .try_partial_piv_lu()
        .map_err(|_| NumericalError::Singular)?
        .inverse();
    let velocity = *state.v_e.as_vector();
    let corrected = rotation * (velocity + correction + skew(&velocity) * angle);
    let coupling = rotation * skew(&velocity) * inverse - skew(&corrected);
    let rows = Matrix::<3, 23>::from_fn(|i, j| match j {
        3..=5 => rotation[(i, j - 3)],
        6..=8 => coupling[(i, j - 6)],
        _ => 0.,
    });
    for i in 0..3 {
        delta[3 + i] = corrected[i] - velocity[i];
    }
    transport_rows(covariance, 3, &rows);
    Ok(())
}

/// Congruence transform for a reset affecting only one small block of rows.
fn transport_rows<const M: usize>(
    covariance: &mut Matrix<23, 23>,
    base: usize,
    rows: &Matrix<M, 23>,
) {
    let transformed = *rows * *covariance;
    let marginal = transformed * rows.T();
    for i in 0..M {
        for j in 0..23 {
            let value = if (base..base + M).contains(&j) {
                marginal[(i.max(j - base), i.min(j - base))]
            } else {
                transformed[(i, j)]
            };
            covariance[(base + i, j)] = value;
            covariance[(j, base + i)] = value;
        }
    }
}

impl BlockConditioner<FACTOR_COLUMNS> for AugmentedConditioner<'_> {
    fn update<const M: usize>(
        &mut self,
        block: &ObservationBlock<FACTOR_COLUMNS, M>,
        kind: MeasurementKind,
        gate: f32,
    ) -> Result<(), ConditionError> {
        let mut augmented = ObservationBlock::<AUGMENTED_COLUMNS, M>::zero(block.rows);
        augmented.residual = block.residual;
        for row in 0..block.rows {
            for column in 0..self.nav_columns {
                augmented.factor[(row, augmented_column(column))] = block.factor[(row, column)];
            }
            if kind == MeasurementKind::RearAxleVelocity {
                if let Some(sensitivity) = self.rear_distance_sensitivity {
                    augmented.factor[(row, super::super::state::ErrorIndex::REAR_DISTANCE)] =
                        sensitivity[row];
                }
                if let Some(sensitivity) = self.rear_mount_sensitivity {
                    for col in 0..3 {
                        augmented.factor[(row, super::super::state::ErrorIndex::MOUNT + col)] =
                            sensitivity[(row, col)];
                    }
                }
                let ou = self.ou[row];
                augmented.residual[row] += ou.integral * self.prior_mean[row];
                augmented.factor[(row, 21 + row)] = -ou.integral;
                augmented.factor[(row, OU_COLUMNS + 2 * row)] = -ou.integral_shared_std;
                augmented.factor[(row, OU_COLUMNS + 2 * row + 1)] = -ou.integral_independent_std;
            }
        }
        self.inner.update(&augmented, kind, gate)
    }
}

impl NavigationFilter {
    /// Construct the experimental 23-error-coordinate navigation filter.
    /// Its navigation marginal and streaming IMU/GNSS inputs retain the
    /// existing API. Residual states are initialized from their stationary prior.
    /// Conditional geometry requires prediction-only gyro apertures between
    /// scheduled constraints (pseudo-measurement stride greater than one).
    pub fn new_gauss_markov_nhc(
        config: FilterConfig,
        state: NominalState,
        prior: Udu<21>,
        epoch_s: f64,
        residual: GaussMarkovNhcConfig,
    ) -> Result<Self, FilterError> {
        if (residual.independent_distance_sensitivity || residual.conditional_mount_sensitivity)
            && config.pseudo_measurement_stride.get() == 1
        {
            return Err(FilterError::Config(ConfigError::InvalidGeometry));
        }
        let mut filter = Self::new(config, state, prior, epoch_s)?;
        filter.gauss_markov = Some(GaussMarkovState::new(residual)?);
        Ok(filter)
    }

    /// Observe the current joint covariance, forecasting pending batches without
    /// committing them or changing any future outputs.
    pub fn gauss_markov_nhc_snapshot(&self) -> Result<Option<GaussMarkovNhcSnapshot>, FilterError> {
        let Some(mut residual) = self.gauss_markov else {
            return Ok(None);
        };
        if let Some(batch) = &self.pending_covariance {
            residual = residual.forecast(&batch.prediction()?)?;
        }
        Ok(Some(GaussMarkovNhcSnapshot {
            epoch_s: self.epoch_s,
            residual_mps: residual.mean,
            covariance: residual.joint(&self.current_covariance()?).0,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn condition_gauss_markov(
        &self,
        navigation: &DenseCovariance,
        prediction: &Prediction,
        observations: Observations,
        gnss_epoch_offset: Option<f32>,
        measured_aperture_s: f32,
        pseudo_valid_duration_s: [f32; 2],
        residual: GaussMarkovState,
    ) -> Result<(DenseCorrection, GaussMarkovState), FilterError> {
        let joint_prior = residual.joint(navigation);
        let mut considered = [false; AUGMENTED_DIM];
        considered[..21].copy_from_slice(&self.config.calibration.considered());
        let mut inner =
            DenseConditioner::<AUGMENTED_COLUMNS, AUGMENTED_DIM, 33>::new(considered, &joint_prior);
        let white = self.config.noise.imu.factor();
        let mean_scale = 1. / measured_aperture_s.sqrt();
        let midpoint = prediction.state_at(prediction.dt * 0.5)?;
        let reference_midpoint = residual
            .config
            .physical_speed_forecast
            .then(|| residual.reference_at(&prediction.start, &midpoint, prediction.dt * 0.5));
        let latent = LatentQuadrature::new(prediction, &midpoint, &self.config, gnss_epoch_offset);
        let rear_column = 27 + latent.columns();
        let turn_column = rear_column
            + if observations.constraints.rear_axle {
                2
            } else {
                0
            };
        let receiver_column = turn_column
            + if observations.constraints.gyro_turn {
                2
            } else {
                0
            };
        let nav_columns = receiver_column + if observations.gnss.is_some() { 6 } else { 0 };
        let mut nav_error = Factor::<21, FACTOR_COLUMNS>::zero();
        prediction.forecast_factors(&white, &mut nav_error);
        scale_sample_noise(&mut nav_error, mean_scale);
        latent.fill_error(prediction.dt, &mut nav_error);
        for row in 0..21 {
            for column in 0..rear_column {
                inner.error[(row, augmented_column(column))] = nav_error[(row, column)];
            }
        }
        let ou = residual.apertures(prediction.dt);
        for (axis, aperture) in ou.iter().enumerate() {
            inner.error[(21 + axis, 21 + axis)] = aperture.phi;
            inner.error[(21 + axis, OU_COLUMNS + 2 * axis)] = aperture.end_std;
        }
        inner.columns = nav_columns + 6;
        let fitted_rate = if observations.constraints.rear_axle
            && (residual.config.independent_distance_sensitivity
                || residual.config.conditional_mount_sensitivity)
        {
            if residual.config.historical_rate_fit {
                residual
                    .rate_history
                    .predict(prediction.dt, &white, residual.config.stable_rate_fit)
                    .or_else(|| residual.gyro_window.predict(prediction.dt))
            } else {
                residual.gyro_window.predict(prediction.dt)
            }
        } else {
            None
        };
        let mut update = AugmentedConditioner {
            inner,
            prior_mean: residual.mean,
            ou,
            nav_columns,
            rear_distance_sensitivity: (observations.constraints.rear_axle
                && residual.config.independent_distance_sensitivity)
                .then(|| {
                    GyroWindow::distance_sensitivity_for_rate(
                        fitted_rate,
                        prediction,
                        navigation,
                        &white,
                    )
                }),
            rear_mount_sensitivity: (observations.constraints.rear_axle
                && residual.config.conditional_mount_sensitivity)
                .then(|| {
                    GyroWindow::mounting_sensitivity(
                        fitted_rate,
                        prediction,
                        &self.config.geometry,
                        core::array::from_fn(|axis| ou[axis].integral * residual.mean[axis]),
                        reference_midpoint.map_or(0., |speed| {
                            speed
                                - 0.5
                                    * (forward_speed(&prediction.start)
                                        + forward_speed(&prediction.euler))
                        }),
                    )
                }),
        };
        let sources = ApertureSources {
            white: &white,
            mean_scale,
            pseudo_valid_duration_s,
            latent: &latent,
            rear_column,
            turn_column,
            receiver_column,
        };
        if let (Some(gnss), Some(offset)) = (observations.gnss, gnss_epoch_offset) {
            self.condition_receiver(
                &mut update,
                prediction,
                &midpoint,
                &sources,
                gnss,
                offset,
                observations.constraints,
            )?;
        } else {
            self.condition_constraints(
                &mut update,
                prediction,
                &midpoint,
                &sources,
                observations.constraints,
            )?;
        }
        let correction = update.inner.finish(rear_column + 6)?;
        let mut covariance = correction.estimate.covariance.0;
        let mut delta = correction.estimate.delta;
        // The coupled velocity/attitude direction belongs to the body-frame
        // NHC likelihood. Absolute GNSS-only corrections use the additive
        // velocity reset, including potentially large reacquisition updates.
        if residual.config.transport_velocity_error
            && correction.diagnostics.blocks[MeasurementKind::RearAxleVelocity.index()].accepted
        {
            transport_velocity(&prediction.end, &mut delta, &mut covariance)?;
        }
        let rear_accepted =
            correction.diagnostics.blocks[MeasurementKind::RearAxleVelocity.index()].accepted;
        let receiver_accepted =
            correction.diagnostics.blocks[MeasurementKind::GnssPosition.index()].accepted
                || correction.diagnostics.blocks[MeasurementKind::GnssVelocity.index()].accepted;
        let corrected_state = prediction.end.inject(&Vector::from_fn(|i, _| delta[i]))?;
        let mut forward_candidate = residual;
        forward_candidate.advance_forward_reference(
            &prediction.start,
            &prediction.end,
            prediction.dt,
        );
        let before_reference = forward_candidate.forward_reference;
        if residual.config.physical_speed_forecast {
            if receiver_accepted {
                forward_candidate.forward_reference = Some(forward_speed(&corrected_state));
            }
            if observations.constraints.rear_axle {
                forward_candidate.forward_trend = residual
                    .rate_history
                    .predict_forward_trend(prediction.dt)
                    .and_then(|trend| trend.advance(prediction.dt * 0.5));
            }
            forward_candidate.forward_active |= rear_accepted;
        }
        let predicted_mean = core::array::from_fn(|i| ou[i].phi * residual.mean[i]);
        let mean = if residual.config.transport_residual_error {
            let speed_chart = if residual.config.transport_mount_speed_error
                && (rear_accepted
                    || (residual.config.physical_speed_forecast
                        && residual.forward_active
                        && receiver_accepted))
            {
                Some(if residual.config.physical_speed_forecast {
                    MountSpeedChart {
                        before: before_reference.unwrap_or_else(|| forward_speed(&prediction.end)),
                        after: forward_candidate
                            .forward_reference
                            .unwrap_or_else(|| forward_speed(&corrected_state)),
                        derivative_state: receiver_accepted.then_some(&corrected_state),
                    }
                } else {
                    MountSpeedChart {
                        before: forward_speed(&prediction.end),
                        after: forward_speed(&corrected_state),
                        derivative_state: Some(&corrected_state),
                    }
                })
            } else {
                None
            };
            transport_residual(predicted_mean, &delta, &mut covariance, speed_chart)?
        } else {
            core::array::from_fn(|i| predicted_mean[i] + delta[21 + i])
        };
        validate_covariance(&covariance)?;
        if !mean.iter().all(|v| v.is_finite()) {
            return Err(NumericalError::NonFinite.into());
        }
        let next = GaussMarkovState {
            mean,
            cross: Matrix::from_fn(|i, j| covariance[(i, 21 + j)]),
            covariance: Matrix::from_fn(|i, j| covariance[(21 + i, 21 + j)]),
            ..forward_candidate
        };
        let correction = DenseCorrection {
            estimate: DenseEstimate {
                delta: Vector::from_fn(|i, _| delta[i]),
                covariance: DenseCovariance(Matrix::from_fn(|i, j| covariance[(i, j)])),
            },
            diagnostics: correction.diagnostics,
        };
        Ok((correction, next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_reset_transports_roll_gauge_when_residual_mean_changes() {
        let prior_mean = [0.2, -0.1];
        let mut gauge = Vector::<23>::zeros();
        gauge[15] = 1.;
        gauge[21] = -prior_mean[1];
        gauge[22] = prior_mean[0];
        let mut covariance = gauge * gauge.T();
        let mut delta = Vector::<23>::zeros();
        delta[15] = 0.1;
        delta[21] = 0.05;
        delta[22] = 0.03;
        let mean = transport_residual(prior_mean, &delta, &mut covariance, None).unwrap();
        gauge[21] = -mean[1];
        gauge[22] = mean[0];
        let expected = gauge * gauge.T();
        for (actual, expected) in covariance.iter().zip(expected.iter()) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn residual_reset_transports_pitch_and_yaw_gauges_when_speed_changes() {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[3] = 5.;
        values[6] = 1.;
        values[16] = 1.;
        let before = NominalState::from_array(values).unwrap();
        values[3] = 7.;
        let after = NominalState::from_array(values).unwrap();
        for (mount, residual, sign) in [(16, 22, -1.), (17, 21, 1.)] {
            let mut gauge = Vector::<23>::zeros();
            gauge[mount] = 1.;
            gauge[residual] = sign * 5.;
            let mut covariance = gauge * gauge.T();
            transport_residual(
                [0.2, -0.1],
                &Vector::zeros(),
                &mut covariance,
                Some(MountSpeedChart {
                    before: forward_speed(&before),
                    after: forward_speed(&after),
                    derivative_state: Some(&after),
                }),
            )
            .unwrap();
            gauge[residual] = sign * 7.;
            let expected = gauge * gauge.T();
            for (actual, expected) in covariance.iter().zip(expected.iter()) {
                assert!((actual - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn velocity_reset_transports_heading_gauge_when_velocity_changes() {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[3..6].copy_from_slice(&[5., 2., 0.1]);
        values[6] = 1.;
        values[16] = 1.;
        let state = NominalState::from_array(values).unwrap();
        let mut gauge = Vector::<23>::zeros();
        gauge[8] = 1.;
        gauge[3] = -state.v_e.y;
        gauge[4] = state.v_e.x;
        let mut covariance = gauge * gauge.T();
        let mut delta = Vector::<23>::zeros();
        delta[8] = 0.1;
        delta[3] = 0.3;
        delta[4] = -0.2;
        transport_velocity(&state, &mut delta, &mut covariance).unwrap();
        gauge[3] = -(state.v_e.y + delta[4]);
        gauge[4] = state.v_e.x + delta[3];
        let expected = gauge * gauge.T();
        for (actual, expected) in covariance.iter().zip(expected.iter()) {
            assert!((actual - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn ou_aperture_joint_moments_match_independent_quadrature() {
        for (dt, tau) in [(0.01_f32, 10.0_f32), (0.01, 0.5), (0.1, 0.3), (2., 0.2)] {
            let sigma = 0.2_f32;
            let ou = OuAperture::new(dt, sigma, tau);
            let dt = f64::from(dt);
            let tau = f64::from(tau);
            let diffusion = (2. / tau).sqrt() * f64::from(sigma);
            let count = 20_000;
            let step = dt / f64::from(count);
            let mut moments = [0.; 3];
            for i in 0..count {
                let t = (f64::from(i) + 0.5) * step;
                let end = diffusion * (-t / tau).exp();
                let integral = diffusion * tau * -(-t / tau).exp_m1();
                moments[0] += end * end * step;
                moments[1] += end * integral * step;
                moments[2] += integral * integral * step;
            }
            let observed = [
                f64::from(ou.end_std).powi(2),
                f64::from(ou.end_std) * f64::from(ou.integral_shared_std),
                f64::from(ou.integral_shared_std).powi(2)
                    + f64::from(ou.integral_independent_std).powi(2),
            ];
            for (actual, expected) in observed.into_iter().zip(moments) {
                assert!(
                    (actual / expected - 1.).abs() < 2e-6,
                    "{actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn joint_update_matches_scalar_navigation_residual_kalman_reference() {
        let dt = 0.1;
        let ou = OuAperture::new(dt, 0.2, 10.);
        let mut p = Matrix::<23, 23>::eye();
        p[(4, 4)] = 0.4;
        p[(21, 21)] = 0.04;
        p[(4, 21)] = 0.02;
        p[(21, 4)] = 0.02;
        let prior = DenseCovariance(p);
        let mut inner = DenseConditioner::<AUGMENTED_COLUMNS, 23, 33>::new([false; 23], &prior);
        for i in 0..21 {
            inner.error[(i, i)] = 1.;
        }
        for axis in 0..2 {
            inner.error[(21 + axis, 21 + axis)] = ou.phi;
            inner.error[(21 + axis, OU_COLUMNS + 2 * axis)] = ou.end_std;
        }
        inner.columns = 35;
        let mut update = AugmentedConditioner {
            inner,
            prior_mean: [0.; 2],
            ou: [ou; 2],
            nav_columns: 29,
            rear_distance_sensitivity: None,
            rear_mount_sensitivity: None,
        };
        let mut block = ObservationBlock::<FACTOR_COLUMNS, 2>::zero(1);
        block.factor[(0, 4)] = dt;
        block.factor[(0, 27)] = 0.002;
        block.residual[0] = 0.03;
        update
            .update(&block, MeasurementKind::RearAxleVelocity, 1e6)
            .unwrap();
        let result = update.inner.finish(33).unwrap();
        let q_end = ou.end_std.powi(2);
        let q_integral = ou.integral_shared_std.powi(2) + ou.integral_independent_std.powi(2);
        let q_cross = ou.end_std * ou.integral_shared_std;
        let innovation_variance = dt * dt * 0.4 + ou.integral.powi(2) * 0.04
            - 2. * dt * ou.integral * 0.02
            + q_integral
            + 0.002_f32.powi(2);
        let c_v = dt * 0.4 - ou.integral * 0.02;
        let c_s = ou.phi * (dt * 0.02 - ou.integral * 0.04) - q_cross;
        let covariance = result.estimate.covariance.0;
        assert!((result.estimate.delta[4] - c_v / innovation_variance * 0.03).abs() < 2e-6);
        assert!((result.estimate.delta[21] - c_s / innovation_variance * 0.03).abs() < 2e-6);
        assert!((covariance[(4, 4)] - (0.4 - c_v * c_v / innovation_variance)).abs() < 2e-6);
        assert!(
            (covariance[(21, 21)]
                - (ou.phi.powi(2) * 0.04 + q_end - c_s * c_s / innovation_variance))
                .abs()
                < 2e-6
        );
        assert!(
            (covariance[(4, 21)] - (ou.phi * 0.02 - c_v * c_s / innovation_variance)).abs() < 2e-6
        );
        assert_eq!(covariance[(4, 21)], covariance[(21, 4)]);
    }

    #[test]
    fn batched_residual_covariance_remains_stationary_and_snapshot_is_read_only() {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[6] = 1.;
        values[16] = 1.;
        values[22] = 1.5;
        let state = NominalState::from_array(values).unwrap();
        let prior = Udu::from_diagonal(Vector::from_array([0.1; 21])).unwrap();
        let mut config = crate::Config::default().filter;
        config.covariance_stride = core::num::NonZeroU16::new(5).unwrap();
        let gm = GaussMarkovNhcConfig {
            stationary_std_mps: [0.2, 0.1],
            correlation_time_s: [10., 5.],
            independent_distance_sensitivity: true,
            conditional_mount_sensitivity: false,
            transport_residual_error: true,
            transport_velocity_error: true,
            transport_mount_speed_error: true,
            stable_rate_fit: true,
            physical_speed_forecast: true,
            historical_rate_fit: true,
        };
        let mut every_aperture = config;
        every_aperture.pseudo_measurement_stride = core::num::NonZeroU16::new(1).unwrap();
        assert!(matches!(
            NavigationFilter::new_gauss_markov_nhc(every_aperture, state, prior, 0., gm),
            Err(FilterError::Config(ConfigError::InvalidGeometry))
        ));
        let mut filter =
            NavigationFilter::new_gauss_markov_nhc(config, state, prior, 0., gm).unwrap();
        let input = ImuInput {
            specific_force: Vector3::new(0., 0., 0.),
            angular_rate: Vector3::new(0., 0., 0.),
        };
        let mut control = filter.clone();
        for n in 1..=12 {
            let interval = ImuInterval {
                start_s: f64::from(n - 1) / 100.,
                end_s: f64::from(n) / 100.,
                input,
            };
            let obs = Observations::default();
            filter.step(interval, obs).unwrap();
            control.step(interval, obs).unwrap();
            let snap = filter.gauss_markov_nhc_snapshot().unwrap().unwrap();
            assert!((snap.covariance[(21, 21)] - 0.04).abs() < 1e-7);
            assert!((snap.covariance[(22, 22)] - 0.01).abs() < 1e-7);
            assert_eq!(snap.covariance[(4, 21)], 0.);
            assert_eq!(snap.epoch_s, interval.end_s);
        }
        assert_eq!(
            filter
                .gauss_markov_nhc_snapshot()
                .unwrap()
                .unwrap()
                .covariance,
            control
                .gauss_markov_nhc_snapshot()
                .unwrap()
                .unwrap()
                .covariance
        );
        assert_eq!(filter.state(), control.state());
    }
}

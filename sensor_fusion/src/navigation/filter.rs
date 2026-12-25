//! One physical aperture, one common covariance factor, one correction.

use super::config::{ConfigError, FilterConfig, MeasurementCovariance};
use super::covariance::{NumericalError, Udu};
use super::dense::{DenseConditioner, DenseCorrection, DenseCovariance, write_forecast};
use super::estimation::{
    self, ConditionError, MeasurementKind, ObservationBlock, UpdateDiagnostics,
};
use super::geodetic::{EARTH_RATE, Ecef, Mat3, Ned, Position};
use super::measurement::{self, Model};
use super::prediction::{ImuInput, Prediction, nominal_end};
use super::state::{ErrorMatrix, ErrorState, ModelError, NominalState};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)] // Tests or unified dependencies can also link std.
use stack_algebra::Float as _;
use stack_algebra::robotics::{Rotation, Vector3};
use stack_algebra::{Factor, MapMut, Matrix, MatrixWrite, Vector, eye};

/// Maximum common factor: prior21 + IMU6 + four Gauss nodes*latent7 + receiver6
/// + constraint4. None of these temporary noise coordinates are filter states.
pub const FACTOR_COLUMNS: usize = 65;
// Prediction uses prior21, IMU6 and up to two nodes with seven sources.
const FORECAST_FACTOR_COLUMNS: usize = 21 + 6 + 2 * 7;
// A vehicle-only correction can add four constraint noise columns.
const IMU_FACTOR_COLUMNS: usize = FORECAST_FACTOR_COLUMNS + 4;

#[cfg(feature = "diagnostic-innovations")]
#[path = "gauss_markov.rs"]
mod gauss_markov;
#[cfg(feature = "diagnostic-innovations")]
#[path = "nhc_geometry.rs"]
mod nhc_geometry;
#[cfg(feature = "diagnostic-innovations")]
use gauss_markov::GaussMarkovState;
#[cfg(feature = "diagnostic-innovations")]
pub use gauss_markov::{GaussMarkovNhcConfig, GaussMarkovNhcSnapshot};

trait BlockConditioner<const C: usize> {
    fn update<const M: usize>(
        &mut self,
        block: &ObservationBlock<C, M>,
        kind: MeasurementKind,
        gate: f32,
    ) -> Result<(), ConditionError>;
}

impl<const C: usize> BlockConditioner<C> for DenseConditioner<'_, C> {
    fn update<const M: usize>(
        &mut self,
        block: &ObservationBlock<C, M>,
        kind: MeasurementKind,
        gate: f32,
    ) -> Result<(), ConditionError> {
        DenseConditioner::update(self, block, kind, gate)
    }
}

/// Initialization lifecycle status. Both phases condition the same complete
/// joint state on all accepted observations; phase never masks gain entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    CoarseAlignment,
    Navigation,
}

/// One nonoverlapping physical IMU aperture. The input is its measured mean.
#[derive(Clone, Copy, Debug)]
pub struct ImuInterval {
    pub start_s: f64,
    pub end_s: f64,
    pub input: ImuInput,
}

/// Receiver PVT at its reported acquisition timestamp.
#[derive(Clone, Copy, Debug)]
pub struct GnssObservation {
    pub stamp_s: f64,
    pub position_e: Position<Ecef>,
    pub velocity_e: Vector3<Ecef>,
    pub velocity_projection: VelocityProjection,
    /// [position ECEF(3), selected velocity coordinates(0,2,3)], including
    /// supplied correlations. Unused trailing rows carry no information.
    pub covariance: MeasurementCovariance<6>,
}

/// Missing velocity components are absent observations, never noisy zero values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VelocityProjection {
    Ecef,
    HorizontalNed(Rotation<Ned, Ecef>),
    Unavailable,
}
impl VelocityProjection {
    pub fn dimensions(self) -> usize {
        match self {
            Self::Ecef => 3,
            Self::HorizontalNed(_) => 2,
            Self::Unavailable => 0,
        }
    }
    pub(crate) fn matrix(self) -> Mat3 {
        match self {
            Self::Ecef => eye!(3),
            Self::HorizontalNed(q) => {
                let mut projection = q.matrix();
                projection
                    .block_mut_at::<1, 3, 2, 0>()
                    .copy_from(&Matrix::<1, 3>::zeros());
                projection
            }
            Self::Unavailable => Matrix::zeros(),
        }
    }
    fn apply(self, model: &mut Model<6>) {
        if matches!(self, Self::Ecef) {
            return;
        }
        if matches!(self, Self::Unavailable) {
            *model.value.segment_mut_at::<3, 3>() = Vector::<3, f64>::zeros();
            model
                .h
                .block_mut_at::<3, 21, 3, 0>()
                .copy_from(&Matrix::<3, 21>::zeros());
            model
                .d
                .block_mut_at::<3, 6, 3, 0>()
                .copy_from(&Matrix::<3, 6>::zeros());
            return;
        }
        let projection = self.matrix();
        let velocity: Vector<3> = model.value.segment_at::<3, 3>().cast();
        *model.value.segment_mut_at::<3, 3>() = (projection * velocity).cast::<f64>();
        model
            .h
            .block_mut_at::<3, 21, 3, 0>()
            .left_mul_in_place(&projection);
        model
            .d
            .block_mut_at::<3, 6, 3, 0>()
            .left_mul_in_place(&projection);
    }
}

/// Applicability is an input contract, not inferred solely from a small residual.
/// A valid gyro-turn interval has negligible transverse car angular rate; it
/// imposes no zero-roll assumption. Slip/bank/suspension can invalidate either.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstraintValidity {
    pub rear_axle: bool,
    pub gyro_turn: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Observations {
    pub gnss: Option<GnssObservation>,
    pub constraints: ConstraintValidity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterError {
    Config(ConfigError),
    Model(ModelError),
    Numerical(NumericalError),
    InvalidEpoch,
    NonContiguousInterval,
    IntervalTooLong,
    InvalidObservation,
    DuplicateObservation,
    ObservationOutsideInterval,
}

impl From<NumericalError> for FilterError {
    fn from(e: NumericalError) -> Self {
        Self::Numerical(e)
    }
}
impl From<estimation::ConditionError> for FilterError {
    fn from(error: estimation::ConditionError) -> Self {
        match error {
            estimation::ConditionError::Numerical(error) => Self::Numerical(error),
            estimation::ConditionError::InvalidGate => Self::Config(ConfigError::InvalidGate),
        }
    }
}
impl From<ModelError> for FilterError {
    fn from(e: ModelError) -> Self {
        Self::Model(e)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StepReport {
    pub epoch_s: f64,
    pub diagnostics: UpdateDiagnostics,
    /// Retained for compatibility. The clock-offset state no longer changes
    /// aperture association, so a completed step reports false.
    pub timing_rejected: bool,
    pub correction: ErrorState,
}

/// Complete state and covariance at one physical epoch, in the coordinates
/// defined by [`NominalState`] and [`super::state::ErrorIndex`]. Constructed
/// only when requested; no history is kept.
#[derive(Clone, Copy, Debug)]
pub struct NavigationSnapshot {
    pub epoch_s: f64,
    pub state: NominalState,
    pub covariance: ErrorMatrix,
    pub phase: Phase,
}

/// Apertures without accepted observation opportunities can accumulate their
/// duration and IMU mean for one covariance forecast. Their nominal states
/// still use individual inputs.
#[derive(Clone, Copy, Debug)]
struct PendingCovariance {
    start: NominalState,
    force_integral: Vector3<super::geodetic::Sensor>,
    angular_integral: Vector3<super::geodetic::Sensor>,
    duration: f32,
    apertures: u16,
}

impl PendingCovariance {
    fn new(start: NominalState) -> Self {
        Self {
            start,
            force_integral: Vector3::new(0., 0., 0.),
            angular_integral: Vector3::new(0., 0., 0.),
            duration: 0.0,
            apertures: 0,
        }
    }

    fn add(&mut self, input: ImuInput, dt: f32) {
        self.force_integral += input.specific_force * dt;
        self.angular_integral += input.angular_rate * dt;
        self.duration += dt;
        self.apertures += 1;
    }

    fn prediction(&self) -> Result<Prediction, ModelError> {
        Prediction::new(
            &self.start,
            ImuInput {
                specific_force: self.force_integral / self.duration,
                angular_rate: self.angular_integral / self.duration,
            },
            self.duration,
        )
    }
}

/// Allocation-free navigation filter. Configuration is immutable after creation.
///
/// The caller associates observations with a not-yet-consumed aperture. A
/// streaming timeline can buffer latency without storing covariance history.
/// This object never conditions twice on an IMU sample or silently repairs P.
#[derive(Clone, Debug)]
pub struct NavigationFilter {
    config: FilterConfig,
    state: NominalState,
    covariance: DenseCovariance,
    pending_covariance: Option<PendingCovariance>,
    epoch_s: f64,
    phase: Phase,
    last_gnss_stamp_s: Option<f64>,
    intervals_since_pseudo: u16,
    pseudo_valid_duration_s: [f32; 2],
    #[cfg(feature = "diagnostic-innovations")]
    gauss_markov: Option<GaussMarkovState>,
}

impl NavigationFilter {
    pub fn new(
        config: FilterConfig,
        state: NominalState,
        prior: Udu<21>,
        epoch_s: f64,
    ) -> Result<Self, FilterError> {
        Self::with_covariance(
            config,
            state,
            DenseCovariance(prior.to_covariance()),
            epoch_s,
        )
    }

    pub(crate) fn with_diagonal_prior(
        config: FilterConfig,
        state: NominalState,
        variances: Vector<21>,
        epoch_s: f64,
    ) -> Result<Self, FilterError> {
        for &variance in variances.as_slice() {
            if !variance.is_finite() {
                return Err(NumericalError::NonFinite.into());
            }
            if variance < 0. {
                return Err(NumericalError::NegativeVariance.into());
            }
        }
        let covariance = DenseCovariance(Matrix::from_diagonal(variances.into_array()));
        Self::with_covariance(config, state, covariance, epoch_s)
    }

    fn with_covariance(
        config: FilterConfig,
        state: NominalState,
        covariance: DenseCovariance,
        epoch_s: f64,
    ) -> Result<Self, FilterError> {
        config.validate().map_err(FilterError::Config)?;
        state.validate()?;
        if !epoch_s.is_finite() {
            return Err(FilterError::InvalidEpoch);
        }
        Ok(Self {
            config,
            state,
            covariance,
            pending_covariance: None,
            epoch_s,
            phase: Phase::CoarseAlignment,
            last_gnss_stamp_s: None,
            intervals_since_pseudo: 0,
            pseudo_valid_duration_s: [0.; 2],
            #[cfg(feature = "diagnostic-innovations")]
            gauss_markov: None,
        })
    }

    pub fn state(&self) -> &NominalState {
        &self.state
    }
    /// The most recent materialized covariance. In a prediction-only batch
    /// this can precede the nominal epoch. Aiding always consumes a flushed prior.
    /// Use [`Self::current_covariance`] when pairing uncertainty with `state()`.
    pub fn covariance(&self) -> &DenseCovariance {
        &self.covariance
    }

    /// Covariance at [`Self::epoch_s`], including any pending prediction batch.
    /// Forecasting is observational: it does not commit or split the batch, so
    /// requesting output cannot change later filter estimates or scheduling.
    /// It uses the same batch prediction approximation as a normal commit.
    pub fn current_covariance(&self) -> Result<DenseCovariance, FilterError> {
        let Some(batch) = &self.pending_covariance else {
            return Ok(self.covariance);
        };
        let mut covariance = DenseCovariance(Matrix::zeros());
        self.flush_covariance(batch, &mut covariance)?;
        Ok(covariance)
    }

    /// Read the complete nominal state and its 21-dimensional error covariance.
    pub fn snapshot(&self) -> Result<NavigationSnapshot, FilterError> {
        Ok(NavigationSnapshot {
            epoch_s: self.epoch_s,
            state: self.state,
            covariance: self.current_covariance()?.to_covariance(),
            phase: self.phase,
        })
    }
    pub fn config(&self) -> &FilterConfig {
        &self.config
    }
    pub fn epoch_s(&self) -> f64 {
        self.epoch_s
    }
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Updates lifecycle status without changing state, covariance or conditioning.
    pub fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
    }

    /// On error, the complete prior remains unchanged. Rejected physical blocks
    /// still allow prediction and the other valid blocks to proceed.
    pub fn step(
        &mut self,
        interval: ImuInterval,
        observations: Observations,
    ) -> Result<StepReport, FilterError> {
        self.step_with_aperture(
            interval,
            observations,
            (interval.end_s - interval.start_s) as f32,
        )
    }

    /// Host experiment: condition this aperture with an independently supplied
    /// rear-velocity noise intensity. The baseline configuration is restored
    /// on success and on error. No estimator state is reinitialized.
    #[cfg(feature = "diagnostic-innovations")]
    pub fn step_with_rear_axle_noise(
        &mut self,
        interval: ImuInterval,
        observations: Observations,
        noise: super::config::SpectralDensity<2>,
    ) -> Result<StepReport, FilterError> {
        let baseline = core::mem::replace(&mut self.config.noise.rear_axle, noise);
        let result = self.step(interval, observations);
        self.config.noise.rear_axle = baseline;
        result
    }

    /// Startup can consume the unused remainder of a physical input aperture.
    /// Its noise is still the variance of the original measured mean. This is
    /// crate-private: general subdivision needs retained shared-noise factors.
    pub(crate) fn step_with_aperture(
        &mut self,
        interval: ImuInterval,
        mut observations: Observations,
        measured_aperture_s: f32,
    ) -> Result<StepReport, FilterError> {
        if !interval.start_s.is_finite()
            || !interval.end_s.is_finite()
            || interval.end_s <= interval.start_s
        {
            return Err(FilterError::InvalidEpoch);
        }
        if interval.start_s != self.epoch_s {
            return Err(FilterError::NonContiguousInterval);
        }
        let dt = (interval.end_s - interval.start_s) as f32;
        if !measured_aperture_s.is_finite() || measured_aperture_s < dt {
            return Err(FilterError::InvalidObservation);
        }
        if dt > self.config.max_interval_s {
            return Err(FilterError::IntervalTooLong);
        }
        let gnss_epoch_offset = if let Some(g) = observations.gnss {
            if !g.stamp_s.is_finite()
                || !g.position_e.is_finite()
                || (g.velocity_projection.dimensions() > 0 && !g.velocity_e.is_finite())
            {
                return Err(FilterError::InvalidObservation);
            }
            if self.last_gnss_stamp_s.is_some_and(|last| g.stamp_s <= last) {
                return Err(FilterError::DuplicateObservation);
            }
            let offset = g.stamp_s - interval.start_s;
            if offset < 0.0 || offset > interval.end_s - interval.start_s {
                return Err(FilterError::ObservationOutsideInterval);
            }
            Some(offset as f32)
        } else {
            None
        };

        // Track only elapsed eligible time. The skipped samples contribute no
        // constraint residual, Jacobian or additional covariance factor.
        let intervals = self.intervals_since_pseudo + 1;
        let pseudo_due = intervals == self.config.pseudo_measurement_stride.get();
        let valid = [
            observations.constraints.rear_axle,
            observations.constraints.gyro_turn,
        ];
        let valid_duration = core::array::from_fn(|family| {
            if valid[family] {
                self.pseudo_valid_duration_s[family] + dt
            } else {
                0.
            }
        });
        if !valid_duration
            .iter()
            .all(|duration: &f32| duration.is_finite())
        {
            return Err(NumericalError::NonFinite.into());
        }
        if !pseudo_due {
            observations.constraints = ConstraintValidity::default();
        }

        let stride = self.config.covariance_stride.get();
        if stride > 1
            && observations.gnss.is_none()
            && !observations.constraints.rear_axle
            && !observations.constraints.gyro_turn
            && measured_aperture_s == dt
            && self
                .pending_covariance
                .is_none_or(|batch| batch.duration + dt <= self.config.max_interval_s)
        {
            let candidate =
                nominal_end(&self.state, interval.input, dt)?.inject(&ErrorState::zeros())?;
            let mut batch = self
                .pending_covariance
                .unwrap_or_else(|| PendingCovariance::new(self.state));
            batch.add(interval.input, dt);
            if !batch.force_integral.is_finite() || !batch.angular_integral.is_finite() {
                return Err(NumericalError::NonFinite.into());
            }
            if batch.apertures == stride {
                let mut candidate_covariance = DenseCovariance(Matrix::zeros());
                self.flush_covariance(&batch, &mut candidate_covariance)?;
                #[cfg(feature = "diagnostic-innovations")]
                let residual_candidate = self
                    .gauss_markov
                    .map(|state| state.forecast(&batch.prediction()?))
                    .transpose()?;
                self.covariance = candidate_covariance;
                #[cfg(feature = "diagnostic-innovations")]
                {
                    self.gauss_markov = residual_candidate;
                }
                self.pending_covariance = None;
            } else {
                self.pending_covariance = Some(batch);
            }
            #[cfg(feature = "diagnostic-innovations")]
            if let Some(state) = &mut self.gauss_markov {
                state.advance_forward_reference(&self.state, &candidate, dt);
                state.record_gyro(
                    interval.input,
                    dt,
                    pseudo_due,
                    measured_aperture_s,
                    false,
                    (&self.state, &candidate, &self.config.noise.imu.factor()),
                );
            }
            self.state = candidate;
            self.epoch_s = interval.end_s;
            self.intervals_since_pseudo = if pseudo_due { 0 } else { intervals };
            self.pseudo_valid_duration_s = if pseudo_due { [0.; 2] } else { valid_duration };
            return Ok(StepReport {
                epoch_s: interval.end_s,
                diagnostics: UpdateDiagnostics::default(),
                timing_rejected: false,
                correction: ErrorState::zeros(),
            });
        }

        // Materialize any preceding unobserved batch before conditioning the
        // current physical aperture. Hold both as local candidates until commit.
        let mut forecast;
        let prior = if let Some(batch) = &self.pending_covariance {
            forecast = DenseCovariance(Matrix::zeros());
            self.flush_covariance(batch, &mut forecast)?;
            &forecast
        } else {
            &self.covariance
        };
        // Borrow large successful payloads in their return storage instead of
        // introducing additional matrix-sized locals on the embedded stack.
        let prediction_storage = Prediction::new(&self.state, interval.input, dt);
        let prediction = prediction_storage.as_ref().map_err(|error| *error)?;
        #[cfg(feature = "diagnostic-innovations")]
        let (correction_storage, residual_candidate) = if let Some(state) = self.gauss_markov {
            let prior_residual = if let Some(batch) = &self.pending_covariance {
                state.forecast(&batch.prediction()?)?
            } else {
                state
            };
            let (correction, residual) = self.condition_gauss_markov(
                prior,
                prediction,
                observations,
                gnss_epoch_offset,
                measured_aperture_s,
                valid_duration,
                prior_residual,
            )?;
            (Ok::<_, FilterError>(correction), Some(residual))
        } else {
            (
                self.condition(
                    prior,
                    prediction,
                    observations,
                    gnss_epoch_offset,
                    measured_aperture_s,
                    valid_duration,
                ),
                None,
            )
        };
        #[cfg(not(feature = "diagnostic-innovations"))]
        let correction_storage = self.condition(
            prior,
            prediction,
            observations,
            gnss_epoch_offset,
            measured_aperture_s,
            valid_duration,
        );
        let correction = correction_storage.as_ref().map_err(|error| *error)?;
        let candidate = prediction.end.inject(&correction.estimate.delta)?;
        // Commit only after all state and factor calculations succeed.
        self.state = candidate;
        self.covariance = correction.estimate.covariance;
        #[cfg(feature = "diagnostic-innovations")]
        {
            self.gauss_markov = residual_candidate;
        }
        self.pending_covariance = None;
        self.epoch_s = interval.end_s;
        self.intervals_since_pseudo = if pseudo_due { 0 } else { intervals };
        self.pseudo_valid_duration_s = if pseudo_due { [0.; 2] } else { valid_duration };
        #[cfg(feature = "diagnostic-innovations")]
        if let Some(state) = &mut self.gauss_markov {
            state.record_gyro(
                interval.input,
                dt,
                pseudo_due,
                measured_aperture_s,
                observations.gnss.is_some(),
                (
                    &prediction.start,
                    &prediction.end,
                    &self.config.noise.imu.factor(),
                ),
            );
        }
        if let Some(g) = observations.gnss {
            self.last_gnss_stamp_s = Some(g.stamp_s);
        }
        Ok(StepReport {
            epoch_s: self.epoch_s,
            diagnostics: correction.diagnostics,
            timing_rejected: false,
            correction: correction.estimate.delta,
        })
    }

    #[inline(never)]
    fn flush_covariance(
        &self,
        batch: &PendingCovariance,
        candidate: &mut DenseCovariance,
    ) -> Result<(), FilterError> {
        let prediction = batch.prediction()?;
        let white = self.config.noise.imu.factor();
        let mut factor = Factor::<21, FORECAST_FACTOR_COLUMNS>::zero();
        prediction.forecast_factors(&white, &mut factor);
        scale_sample_noise(&mut factor, 1.0 / batch.duration.sqrt());
        let midpoint = prediction.state_at(prediction.dt * 0.5)?;
        let latent = LatentQuadrature::new(&prediction, &midpoint, &self.config, None);
        latent.fill_error(prediction.dt, &mut factor);
        write_forecast(&self.covariance, &factor, 27 + latent.columns(), candidate)?;
        Ok(())
    }

    fn condition(
        &self,
        covariance: &DenseCovariance,
        prediction: &Prediction,
        observations: Observations,
        gnss_epoch_offset: Option<f32>,
        measured_aperture_s: f32,
        pseudo_valid_duration_s: [f32; 2],
    ) -> Result<DenseCorrection, FilterError> {
        if observations.gnss.is_some() {
            self.condition_with_capacity::<FACTOR_COLUMNS>(
                covariance,
                prediction,
                observations,
                gnss_epoch_offset,
                measured_aperture_s,
                pseudo_valid_duration_s,
            )
        } else {
            self.condition_with_capacity::<IMU_FACTOR_COLUMNS>(
                covariance,
                prediction,
                observations,
                None,
                measured_aperture_s,
                pseudo_valid_duration_s,
            )
        }
    }

    // Keep the larger receiver source factor out of the common IMU stack.
    #[inline(never)]
    fn condition_with_capacity<const C: usize>(
        &self,
        covariance: &DenseCovariance,
        prediction: &Prediction,
        observations: Observations,
        gnss_epoch_offset: Option<f32>,
        measured_aperture_s: f32,
        pseudo_valid_duration_s: [f32; 2],
    ) -> Result<DenseCorrection, FilterError> {
        let mut update =
            DenseConditioner::<C>::new(self.config.calibration.considered(), covariance);
        let white = self.config.noise.imu.factor();
        let mean_scale = 1.0 / measured_aperture_s.sqrt();
        prediction.forecast_factors(&white, &mut update.error);
        scale_sample_noise(&mut update.error, mean_scale);
        let midpoint = prediction.state_at(prediction.dt * 0.5)?;
        let latent = LatentQuadrature::new(prediction, &midpoint, &self.config, gnss_epoch_offset);
        latent.fill_error(prediction.dt, &mut update.error);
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
        update.columns = receiver_column + if observations.gnss.is_some() { 6 } else { 0 };
        debug_assert!(update.columns <= C);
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
        Ok(update.finish(rear_column)?)
    }

    // The receiver model is evaluated once. Build and gate one physical block
    // at a time; retain only its prepared innovations for subsequent blocks.
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::op_ref)]
    fn condition_receiver<const C: usize>(
        &self,
        update: &mut impl BlockConditioner<C>,
        prediction: &Prediction,
        midpoint: &NominalState,
        sources: &ApertureSources<'_>,
        gnss: GnssObservation,
        offset: f32,
        validity: ConstraintValidity,
    ) -> Result<(), FilterError> {
        let dense = prediction.dense(offset)?;
        let mut instantaneous =
            measurement::gnss_at_timestamp(&dense.state, prediction.input, &self.config.geometry);
        let mut model = Prediction::transport_gnss(&dense, &instantaneous);
        gnss.velocity_projection.apply(&mut model);
        gnss.velocity_projection.apply(&mut instantaneous);
        let local_h = instantaneous.h;

        let gates = self.config.gates.limits();
        let dimensions = gnss.velocity_projection.dimensions();
        let noise = gnss.covariance.factor();
        let mut velocity = ObservationBlock::<C, 3>::zero(dimensions);
        if dimensions != 0 {
            let projected = gnss.velocity_projection.matrix() * gnss.velocity_e.as_vector();
            for row in 0..dimensions {
                velocity.residual[row] = projected[row] - model.value[row + 3] as f32;
            }
            sources.fill_block(&mut velocity, &model, 3, &local_h, offset, false);
            add_block_noise(&mut velocity, &noise, 3, sources.receiver_column, 1.0);
            let gate = if dimensions == 2 {
                self.config.gates.gnss_horizontal_velocity
            } else {
                gates[MeasurementKind::GnssVelocity.index()]
            };
            update.update(&velocity, MeasurementKind::GnssVelocity, gate)?;
        }

        let mut position = ObservationBlock::<C, 3>::zero(3);
        for row in 0..3 {
            position.residual[row] = (gnss.position_e[row] - model.value[row]) as f32;
        }
        sources.fill_block(&mut position, &model, 0, &local_h, offset, false);
        add_block_noise(&mut position, &noise, 0, sources.receiver_column, 1.0);
        update.update(
            &position,
            MeasurementKind::GnssPosition,
            gates[MeasurementKind::GnssPosition.index()],
        )?;
        self.condition_constraints(update, prediction, midpoint, sources, validity)
    }

    #[inline(never)]
    fn condition_constraints<const C: usize>(
        &self,
        update: &mut impl BlockConditioner<C>,
        prediction: &Prediction,
        midpoint: &NominalState,
        sources: &ApertureSources<'_>,
        validity: ConstraintValidity,
    ) -> Result<(), FilterError> {
        if !validity.rear_axle && !validity.gyro_turn {
            return Ok(());
        }
        let model = prediction.integrated_constraints_selected(
            &self.config.geometry,
            validity.rear_axle,
            validity.gyro_turn,
        );
        let local_h = if sources.latent.columns() != 0 {
            measurement::constraints_selected(
                midpoint,
                prediction.input,
                &self.config.geometry,
                validity.rear_axle,
                validity.gyro_turn,
            )
            .h
        } else {
            Matrix::zeros()
        };
        // A selected constraint average has independent covariance R/T.
        // Its residual is integrated over the raw aperture h, giving the
        // factor sqrt(h)*sqrt(h/T)*sqrt(R). Shared sources are unchanged.
        let scale = |family: usize| {
            prediction.dt.sqrt() * (prediction.dt / sources.pseudo_valid_duration_s[family]).sqrt()
        };
        let gates = self.config.gates.limits();

        // Reverse physical and scalar order matches the existing conditioner.
        let mut turn = ObservationBlock::<C, 2>::zero(if validity.gyro_turn { 2 } else { 0 });
        if validity.gyro_turn {
            for row in 0..2 {
                turn.residual[row] = -model.value[row + 2] as f32;
            }
            sources.fill_block(&mut turn, &model, 2, &local_h, prediction.dt, true);
            add_block_noise(
                &mut turn,
                &self.config.noise.gyro_turn.factor(),
                0,
                sources.turn_column,
                scale(1),
            );
            update.update(
                &turn,
                MeasurementKind::GyroTurn,
                gates[MeasurementKind::GyroTurn.index()],
            )?;
        }
        if validity.rear_axle {
            let mut rear = ObservationBlock::<C, 2>::zero(2);
            for row in 0..2 {
                rear.residual[row] = -model.value[row] as f32;
            }
            sources.fill_block(&mut rear, &model, 0, &local_h, prediction.dt, true);
            add_block_noise(
                &mut rear,
                &self.config.noise.rear_axle.factor(),
                0,
                sources.rear_column,
                scale(0),
            );
            update.update(
                &rear,
                MeasurementKind::RearAxleVelocity,
                gates[MeasurementKind::RearAxleVelocity.index()],
            )?;
        }
        Ok(())
    }
}

/// Immutable source maps, shared by every physical measurement of one aperture.
struct ApertureSources<'a> {
    white: &'a Matrix<6, 6>,
    mean_scale: f32,
    pseudo_valid_duration_s: [f32; 2],
    latent: &'a LatentQuadrature,
    rear_column: usize,
    turn_column: usize,
    receiver_column: usize,
}

impl ApertureSources<'_> {
    fn fill_block<const C: usize, const M: usize, const N: usize>(
        &self,
        block: &mut ObservationBlock<C, M>,
        model: &Model<N>,
        first: usize,
        local_h: &Matrix<N, 21>,
        epoch: f32,
        integrated: bool,
    ) {
        for row in 0..block.rows {
            let axis = first + row;
            let h = model.h.block::<1, 21>(axis, 0).expect("observation axis");
            let d = model.d.block::<1, 6>(axis, 0).expect("observation axis");
            let destination = block.factor.row_mut(row);
            for (column, value) in destination[..21].iter_mut().enumerate() {
                *value = h[(0, column)];
            }
            self.white.upper_triangular().premul_into(
                &d,
                &mut MapMut::<1, 6, _>::from_slice(&mut destination[21..27])
                    .expect("IMU columns fit"),
            );
            for value in &mut destination[21..27] {
                *value *= self.mean_scale;
            }
        }
        self.latent
            .fill_block(block, first, local_h, epoch, integrated);
    }
}

fn add_block_noise<const C: usize, const M: usize, const K: usize>(
    block: &mut ObservationBlock<C, M>,
    noise: &Matrix<K, K>,
    first: usize,
    column: usize,
    scale: f32,
) {
    for row in 0..block.rows {
        for c in 0..K {
            block.factor[row][column + c] = noise[(first + row, c)] * scale;
        }
    }
}

fn scale_sample_noise<const C: usize>(error: &mut Factor<21, C>, scale: f32) {
    for row in error.rows_mut().take(9) {
        for value in &mut row[21..27] {
            *value *= scale;
        }
    }
}

/// Nonzero coefficients of B, AB and A^2B for one driving-noise source.
/// Store these once, then construct only the currently needed source vector.
#[derive(Clone, Copy)]
struct DrivingResponse {
    bias_clock: Vector<7>,
    acceleration: Vector3<Ecef>,
    angular_rate: Vector3<Ecef>,
    acceleration_rate: Vector3<Ecef>,
    angular_rate_rate: Vector3<Ecef>,
}

impl DrivingResponse {
    const ZERO: Self = Self {
        bias_clock: Vector::from_columns([[0.0; 7]]),
        acceleration: Vector3::from_array([0.0; 3]),
        angular_rate: Vector3::from_array([0.0; 3]),
        acceleration_rate: Vector3::from_array([0.0; 3]),
        angular_rate_rate: Vector3::from_array([0.0; 3]),
    };

    fn project<const N: usize>(
        &self,
        h: &Matrix<N, 21>,
        row: usize,
        include_quadratic: bool,
    ) -> [f32; 3] {
        // Only the nonzero blocks of B, AB and A²B can contribute.
        let mut constant = h[(row, 18)] * self.bias_clock[6];
        let mut linear = 0.;
        let mut quadratic = 0.;
        for axis in 0..3 {
            let velocity = h[(row, 3 + axis)];
            let attitude = h[(row, 6 + axis)];
            constant += h[(row, 9 + axis)] * self.bias_clock[axis]
                + h[(row, 12 + axis)] * self.bias_clock[3 + axis];
            linear += velocity * self.acceleration[axis] + attitude * self.angular_rate[axis];
            if include_quadratic {
                quadratic += h[(row, axis)] * self.acceleration[axis]
                    + velocity * self.acceleration_rate[axis]
                    + attitude * self.angular_rate_rate[axis];
            }
        }
        [constant, linear, quadratic]
    }
}

/// Positive second-order frozen-system quadrature, split at the receiver epoch.
/// The source order is invariant across prediction and every observation.
struct LatentQuadrature {
    responses: [DrivingResponse; 7],
    source_count: usize,
    nodes: [(f32, f32); 4],
    node_count: usize,
}

impl LatentQuadrature {
    fn new(
        prediction: &Prediction,
        midpoint: &NominalState,
        config: &FilterConfig,
        gnss_epoch_offset: Option<f32>,
    ) -> Self {
        let intensity = config.noise.bias_clock.factor();
        let mut result = Self {
            responses: [DrivingResponse::ZERO; 7],
            source_count: 0,
            nodes: [(0.0, 0.0); 4],
            node_count: 0,
        };
        let force = midpoint
            .q_es
            .rotate(prediction.input.specific_force + midpoint.b_f);
        for c in 0..7 {
            if intensity[(c, c)] == 0.0 {
                continue;
            }
            let acceleration = midpoint.q_es.rotate(Vector3::from_array([
                intensity[(0, c)],
                intensity[(1, c)],
                intensity[(2, c)],
            ]));
            let angular_rate = midpoint.q_es.rotate(Vector3::from_array([
                intensity[(3, c)],
                intensity[(4, c)],
                intensity[(5, c)],
            ]));
            let coriolis = EARTH_RATE.cross(&acceleration);
            let attitude_acceleration = force.cross(&angular_rate);
            let earth_rotation = EARTH_RATE.cross(&angular_rate);
            result.responses[result.source_count] = DrivingResponse {
                bias_clock: Vector::from_fn(|row, _| intensity[(row, c)]),
                acceleration,
                angular_rate,
                acceleration_rate: Vector3::from_array(core::array::from_fn(|row| {
                    -2.0 * coriolis[row] - attitude_acceleration[row]
                })),
                angular_rate_rate: -earth_rotation,
            };
            result.source_count += 1;
        }
        if result.source_count != 0 {
            let split = gnss_epoch_offset.unwrap_or(prediction.dt);
            for (lo, hi) in [(0.0, split), (split, prediction.dt)] {
                if hi <= lo {
                    continue;
                }
                let scale = ((hi - lo) * 0.5).sqrt();
                for node in [0.211_324_87_f32, 0.788_675_1_f32] {
                    result.nodes[result.node_count] = (lo + node * (hi - lo), scale);
                    result.node_count += 1;
                }
            }
        }
        result
    }

    fn columns(&self) -> usize {
        self.source_count * self.node_count
    }

    fn fill_error<const C: usize>(&self, dt: f32, error: &mut Factor<21, C>) {
        for (source, response) in self.responses[..self.source_count].iter().enumerate() {
            for (node, &(impulse, scale)) in self.nodes[..self.node_count].iter().enumerate() {
                let remaining = dt - impulse;
                let quadratic = 0.5 * remaining * remaining;
                let column = 27 + node * self.source_count + source;
                for axis in 0..3 {
                    error[(axis, column)] = scale * (quadratic * response.acceleration[axis]);
                    error[(3 + axis, column)] = scale
                        * (remaining * response.acceleration[axis]
                            + quadratic * response.acceleration_rate[axis]);
                    error[(6 + axis, column)] = scale
                        * (remaining * response.angular_rate[axis]
                            + quadratic * response.angular_rate_rate[axis]);
                    error[(9 + axis, column)] = scale * response.bias_clock[axis];
                    error[(12 + axis, column)] = scale * response.bias_clock[3 + axis];
                }
                error[(18, column)] = scale * response.bias_clock[6];
            }
        }
    }

    fn fill_block<const C: usize, const M: usize, const N: usize>(
        &self,
        block: &mut ObservationBlock<C, M>,
        first: usize,
        h: &Matrix<N, 21>,
        epoch: f32,
        integrated: bool,
    ) {
        // GNSS sees only nodes before its capture epoch. A vehicle
        // constraint integrates the response up to the aperture end.
        let mut weights = [([0.; 3], 0.); 4];
        let mut nodes = 0;
        for &(impulse, scale) in &self.nodes[..self.node_count] {
            if impulse > epoch {
                break;
            }
            let span = epoch - impulse;
            let half_span_squared = 0.5 * span * span;
            let coefficients = if integrated {
                [span, half_span_squared, 0.]
            } else {
                [1., span, half_span_squared]
            };
            weights[nodes] = (coefficients, scale);
            nodes += 1;
        }
        if nodes == 0 {
            return;
        }

        for (source, response) in self.responses[..self.source_count].iter().enumerate() {
            for row in 0..block.rows {
                let [constant, linear, quadratic] = response.project(h, first + row, !integrated);
                let destination = block.factor.row_mut(row);
                for (node, &([w0, w1, w2], scale)) in weights[..nodes].iter().enumerate() {
                    let column = 27 + node * self.source_count + source;
                    destination[column] = scale * (w0 * constant + w1 * linear + w2 * quadratic);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latent_observation_projection_matches_dense_response() {
        fn basis(response: &DrivingResponse) -> (ErrorState, ErrorState, ErrorState) {
            let mut b = ErrorState::zeros();
            let mut ab = ErrorState::zeros();
            let mut aab = ErrorState::zeros();
            for row in 0..3 {
                b[9 + row] = response.bias_clock[row];
                b[12 + row] = response.bias_clock[3 + row];
                ab[3 + row] = response.acceleration[row];
                ab[6 + row] = response.angular_rate[row];
                aab[row] = response.acceleration[row];
                aab[3 + row] = response.acceleration_rate[row];
                aab[6 + row] = response.angular_rate_rate[row];
            }
            b[18] = response.bias_clock[6];
            (b, ab, aab)
        }

        let mut latent = LatentQuadrature {
            responses: [DrivingResponse::ZERO; 7],
            source_count: 1,
            nodes: [(0.001, 0.08), (0.004, 0.03), (0.007, 0.045), (0.009, 0.028)],
            node_count: 4,
        };
        latent.responses[0] = DrivingResponse {
            bias_clock: Vector::from_array([0.2, -0.1, 0.3, -0.4, 0.5, 0.6, 0.7]),
            acceleration: Vector3::new(0.1, -0.5, 0.2),
            angular_rate: Vector3::new(-0.3, 0.4, 0.8),
            acceleration_rate: Vector3::new(0.4, 0.2, -0.6),
            angular_rate_rate: Vector3::new(0.3, -0.2, 0.9),
        };
        let h = Matrix::<4, 21>::from_fn(|r, c| ((r * 7 + c * 3) % 19) as f32 * 0.13 - 1.);
        let (b, ab, aab) = basis(&latent.responses[0]);
        for (epoch, integrated) in [(0., false), (0.008, false), (0.01, true)] {
            let mut block = ObservationBlock::<31, 2>::zero(2);
            latent.fill_block(&mut block, 1, &h, epoch, integrated);
            for (node, &(impulse, scale)) in latent.nodes.iter().enumerate() {
                for row in 0..2 {
                    let expected = if impulse > epoch {
                        0.
                    } else {
                        let span = epoch - impulse;
                        let direction = if integrated {
                            b * span + ab * (0.5 * span * span)
                        } else {
                            b + ab * span + aab * (0.5 * span * span)
                        };
                        scale * (h.block::<1, 21>(1 + row, 0).unwrap() * direction)[0]
                    };
                    assert!((block.factor[(row, 27 + node)] - expected).abs() < 2e-8);
                }
            }
        }
    }

    #[test]
    fn velocity_projection_preserves_ecef_and_selects_observed_rows() {
        let original = Model::<6> {
            value: Vector::from_fn(|r, _| r as f64 + 1.),
            h: Matrix::from_fn(|r, c| (r * 21 + c + 1) as f32),
            d: Matrix::from_fn(|r, c| (r * 6 + c + 1) as f32),
        };
        let mut ecef = original;
        // Identity projection must not narrow the f64 model value through f32.
        ecef.value[3] += 1.0e-10;
        let exact_ecef = ecef;
        VelocityProjection::Ecef.apply(&mut ecef);
        assert_eq!(ecef.value, exact_ecef.value);
        assert_eq!(ecef.h, original.h);
        assert_eq!(ecef.d, original.d);

        for (projection, retained) in [
            (VelocityProjection::HorizontalNed(Rotation::identity()), 5),
            (VelocityProjection::Unavailable, 3),
        ] {
            let mut projected = original;
            projection.apply(&mut projected);
            for r in 0..6 {
                assert_eq!(
                    projected.value[r],
                    if r < retained { original.value[r] } else { 0. }
                );
                for c in 0..21 {
                    assert_eq!(
                        projected.h[(r, c)],
                        if r < retained { original.h[(r, c)] } else { 0. }
                    );
                }
                for c in 0..6 {
                    assert_eq!(
                        projected.d[(r, c)],
                        if r < retained { original.d[(r, c)] } else { 0. }
                    );
                }
            }
        }
    }

    #[test]
    fn batch_keeps_nominal_cadence_and_flushes_before_partial_apertures() {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[6] = 1.;
        values[16] = 1.;
        let state = NominalState::from_array(values).unwrap();
        let mut config = crate::Config::default().filter;
        let prior = Udu::from_diagonal(Vector::from_array([0.1; 21])).unwrap();
        let mut regular = NavigationFilter::new(config, state, prior, 0.).unwrap();
        config.covariance_stride = core::num::NonZeroU16::new(5).unwrap();
        let mut batched = NavigationFilter::new(config, state, prior, 0.).unwrap();
        let input = ImuInput {
            specific_force: Vector3::new(9.8, 0., 0.),
            angular_rate: Vector3::new(0., 0., 0.1),
        };
        let observation = Observations::default();
        let first = ImuInterval {
            start_s: 0.,
            end_s: 0.01,
            input,
        };
        batched.step(first, observation).unwrap();
        regular.step(first, observation).unwrap();
        assert_eq!(batched.state().to_array(), regular.state().to_array());
        assert_eq!(batched.covariance().to_covariance(), prior.to_covariance());

        let mut invalid = observation;
        invalid.gnss = Some(GnssObservation {
            stamp_s: f64::NAN,
            position_e: state.x_e,
            velocity_e: Vector3::new(0., 0., 0.),
            velocity_projection: VelocityProjection::Unavailable,
            covariance: MeasurementCovariance::diagonal(Vector::from_array([1.; 6])).unwrap(),
        });
        let second = ImuInterval {
            start_s: 0.01,
            end_s: 0.02,
            input,
        };
        assert!(matches!(
            batched.step(second, invalid),
            Err(FilterError::InvalidObservation)
        ));
        assert_eq!(batched.epoch_s(), 0.01);
        assert_eq!(batched.pending_covariance.as_ref().unwrap().apertures, 1);

        batched
            .step_with_aperture(second, observation, 0.02)
            .unwrap();
        regular
            .step_with_aperture(second, observation, 0.02)
            .unwrap();
        assert!(batched.pending_covariance.is_none());
        assert_eq!(batched.state().to_array(), regular.state().to_array());
        let delta = batched.covariance().to_covariance() - regular.covariance().to_covariance();
        assert!(delta.iter().all(|value| value.abs() <= 1.0e-7));
    }

    fn prediction_flush_fixture() -> (NavigationFilter, ImuInput) {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[3..6].copy_from_slice(&[0.1, 0.01, 0.02]);
        values[6] = 1.;
        values[16] = 1.;
        values[21..23].fill(1.);
        let state = NominalState::from_array(values).unwrap();
        let mut config = crate::Config::default().filter;
        config.covariance_stride = core::num::NonZeroU16::new(5).unwrap();
        let covariance = Matrix::from_fn(|r, c| if r == c { 0.1 } else { 0.001 });
        let prior = Udu::from_covariance(&covariance).unwrap();
        let filter = NavigationFilter::new(config, state, prior, 0.).unwrap();
        let input = ImuInput {
            specific_force: Vector3::new(9.8, 0.15, -0.1),
            angular_rate: Vector3::new(0.01, -0.02, 0.1),
        };
        (filter, input)
    }

    #[test]
    fn snapshot_forecast_matches_a_commit_without_splitting_the_live_batch() {
        let (mut observed, input) = prediction_flush_fixture();
        let mut untouched = observed.clone();
        let mut committed = observed.clone();
        committed.config.covariance_stride = core::num::NonZeroU16::new(3).unwrap();
        let original = observed.covariance().to_covariance();
        assert_eq!(
            observed.current_covariance().unwrap().to_covariance(),
            original
        );
        for sample in 1..=3 {
            let interval = ImuInterval {
                start_s: f64::from(sample - 1) * 0.01,
                end_s: f64::from(sample) * 0.01,
                input: ImuInput {
                    specific_force: input.specific_force,
                    angular_rate: input.angular_rate * sample as f32,
                },
            };
            for filter in [&mut observed, &mut untouched, &mut committed] {
                filter.step(interval, Observations::default()).unwrap();
            }
        }
        assert!(committed.pending_covariance.is_none());
        assert_eq!(observed.pending_covariance.as_ref().unwrap().apertures, 3);
        let snapshot = observed.snapshot().unwrap();
        assert_eq!(snapshot.epoch_s, observed.epoch_s());
        assert_eq!(snapshot.state, *committed.state());
        assert_eq!(snapshot.phase, observed.phase());
        assert_eq!(snapshot.covariance, committed.covariance().to_covariance());
        assert_ne!(snapshot.covariance, original);
        assert_eq!(observed.covariance().to_covariance(), original);
        assert_eq!(observed.pending_covariance.as_ref().unwrap().apertures, 3);

        // Further samples must take exactly the same production path whether
        // or not the intermediate snapshot was requested.
        for sample in 4..=5 {
            let interval = ImuInterval {
                start_s: f64::from(sample - 1) * 0.01,
                end_s: f64::from(sample) * 0.01,
                input,
            };
            observed.step(interval, Observations::default()).unwrap();
            untouched.step(interval, Observations::default()).unwrap();
        }
        assert!(observed.pending_covariance.is_none());
        assert_eq!(observed.state(), untouched.state());
        assert_eq!(
            observed.covariance().to_covariance(),
            untouched.covariance().to_covariance()
        );
    }

    #[test]
    fn dedicated_forecast_matches_prediction_through_conditioner() {
        let (filter, input) = prediction_flush_fixture();
        let prior = filter.covariance().to_covariance();
        for intervals in [1, 5] {
            let mut batch = PendingCovariance::new(*filter.state());
            for _ in 0..intervals {
                batch.add(input, 1.0 / 128.0);
            }
            let prediction = batch.prediction().unwrap();
            let reference = filter
                .condition(
                    filter.covariance(),
                    &prediction,
                    Observations::default(),
                    None,
                    batch.duration,
                    [0.0; 2],
                )
                .unwrap();
            let mut candidate = DenseCovariance(Matrix::zeros());
            filter.flush_covariance(&batch, &mut candidate).unwrap();
            assert_eq!(candidate.0, reference.estimate.covariance.0);
            assert_eq!(filter.covariance().to_covariance(), prior);
        }
    }

    #[cfg(feature = "diagnostic-innovations")]
    #[test]
    fn diagnostic_rear_noise_override_uses_full_step_and_restores_baseline() {
        let (mut filter, input) = prediction_flush_fixture();
        filter.config.pseudo_measurement_stride = core::num::NonZeroU16::new(1).unwrap();
        let baseline = filter.config.noise.rear_axle.intensity();
        let noise =
            super::super::config::SpectralDensity::diagonal(Vector::from_array([0.2, 0.01]))
                .unwrap();
        let mut reference = filter.clone();
        reference.config.noise.rear_axle = noise;
        let observations = Observations {
            gnss: None,
            constraints: ConstraintValidity {
                rear_axle: true,
                gyro_turn: false,
            },
        };
        let interval = ImuInterval {
            start_s: 0.,
            end_s: 0.01,
            input,
        };
        filter
            .step_with_rear_axle_noise(interval, observations, noise)
            .unwrap();
        reference.step(interval, observations).unwrap();
        assert_eq!(filter.state(), reference.state());
        assert_eq!(
            filter.covariance().to_covariance(),
            reference.covariance().to_covariance()
        );
        assert_eq!(filter.config.noise.rear_axle.intensity(), baseline);
        assert!(matches!(
            filter.step_with_rear_axle_noise(interval, observations, noise),
            Err(FilterError::NonContiguousInterval)
        ));
        assert_eq!(filter.config.noise.rear_axle.intensity(), baseline);
        assert_eq!(filter.epoch_s(), interval.end_s);
    }

    #[test]
    fn batch_restarts_after_gnss_nhc_and_prediction_commits() {
        let (mut filter, input) = prediction_flush_fixture();
        let dt = 1.0 / 128.0;
        for (index, pending) in [1, 2, 3, 0, 1, 2, 3, 4, 0, 0, 1, 2, 3, 4, 0]
            .into_iter()
            .enumerate()
        {
            let sample = index + 1;
            let start_s = index as f64 * dt;
            let covariance_before = filter.covariance().to_covariance();
            let gnss = (sample == 4).then(|| {
                let midpoint = Prediction::new(filter.state(), input, dt as f32)
                    .unwrap()
                    .state_at(dt as f32 * 0.5)
                    .unwrap();
                let model = measurement::gnss(&midpoint, input, &filter.config().geometry);
                GnssObservation {
                    stamp_s: start_s + dt * 0.5,
                    position_e: Position::new(model.value[0], model.value[1], model.value[2]),
                    velocity_e: Vector3::new(0., 0., 0.),
                    velocity_projection: VelocityProjection::Unavailable,
                    covariance: MeasurementCovariance::diagonal(Vector::from_array([1.; 6]))
                        .unwrap(),
                }
            });
            let report = filter
                .step(
                    ImuInterval {
                        start_s,
                        end_s: start_s + dt,
                        input,
                    },
                    Observations {
                        gnss,
                        constraints: ConstraintValidity {
                            rear_axle: true,
                            gyro_turn: false,
                        },
                    },
                )
                .unwrap();
            assert_eq!(
                report.diagnostics.blocks[MeasurementKind::GnssPosition.index()].accepted,
                sample == 4
            );
            assert_eq!(
                report.diagnostics.blocks[MeasurementKind::RearAxleVelocity.index()].present,
                sample == 10
            );
            assert_eq!(
                filter
                    .pending_covariance
                    .as_ref()
                    .map_or(0, |batch| batch.apertures),
                pending,
                "sample {sample}"
            );
            assert_eq!(
                filter.covariance().to_covariance() == covariance_before,
                pending != 0
            );
        }
    }

    #[test]
    fn imu_only_workspace_matches_full_capacity() {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[3..6].copy_from_slice(&[1., 4., 0.2]);
        values[6] = 1.;
        values[16] = 1.;
        let state = NominalState::from_array(values).unwrap();
        let input = ImuInput {
            specific_force: Vector3::new(9.8, 0.1, -0.2),
            angular_rate: Vector3::new(0.01, 0.02, 0.2),
        };
        let config = crate::Config::default().filter;
        let prior = Udu::from_diagonal(Vector::from_array([0.1; 21])).unwrap();
        let filter = NavigationFilter::new(config, state, prior, 0.).unwrap();
        let prediction = Prediction::new(&state, input, 0.01).unwrap();
        for (rear_axle, gyro_turn) in [(false, false), (true, false), (false, true), (true, true)] {
            let observations = Observations {
                gnss: None,
                constraints: ConstraintValidity {
                    rear_axle,
                    gyro_turn,
                },
            };
            let small = filter
                .condition(
                    filter.covariance(),
                    &prediction,
                    observations,
                    None,
                    0.01,
                    [0.01; 2],
                )
                .unwrap();
            let full = filter
                .condition_with_capacity::<FACTOR_COLUMNS>(
                    filter.covariance(),
                    &prediction,
                    observations,
                    None,
                    0.01,
                    [0.01; 2],
                )
                .unwrap();
            assert_eq!(small.estimate.delta, full.estimate.delta);
            assert_eq!(
                small.estimate.covariance.to_covariance(),
                full.estimate.covariance.to_covariance()
            );
            assert_eq!(
                small.diagnostics.accepted_rows,
                full.diagnostics.accepted_rows
            );
        }
    }
}

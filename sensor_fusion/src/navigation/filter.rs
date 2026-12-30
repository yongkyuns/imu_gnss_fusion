//! One physical aperture, one common covariance factor, one correction.

use super::config::{ConfigError, FilterConfig, MeasurementCovariance};
use super::covariance::{NumericalError, Udu};
use super::dense::DenseCovariance;
#[cfg(test)]
use super::estimation::MeasurementKind;
use super::estimation::{self, UpdateDiagnostics};
use super::geodetic::{Ecef, Mat3, Ned, Position};
#[cfg(any(test, feature = "schmidt-turn"))]
use super::measurement;
use super::measurement::Model;
use super::prediction::{ImuInput, Prediction, nominal_end};
use super::state::{ErrorMatrix, ErrorState, ModelError, NominalState};
use stack_algebra::robotics::{Rotation, Vector3};
use stack_algebra::{Matrix, MatrixWrite, Vector, eye};

mod conditioning;
mod sources;

#[cfg(feature = "schmidt-turn")]
#[path = "schmidt_turn.rs"]
mod schmidt_turn;
#[cfg(feature = "schmidt-turn")]
#[path = "turn_axis_aperture.rs"]
mod turn_axis_aperture;
#[cfg(feature = "schmidt-turn")]
pub use schmidt_turn::SchmidtTurnModel;
#[cfg(feature = "schmidt-turn")]
use schmidt_turn::SchmidtTurnState;

/// Maximum common factor: prior21 + IMU6 + four Gauss nodes*latent7 + receiver6
/// + constraint4. None of these temporary noise coordinates are filter states.
pub const FACTOR_COLUMNS: usize = sources::LATENT_SOURCE_START + 4 * 7 + 6 + 4;
// Prediction uses prior21, IMU6 and up to two nodes with seven sources.
const FORECAST_FACTOR_COLUMNS: usize = sources::LATENT_SOURCE_START + 2 * 7;
// A vehicle-only correction can add four constraint noise columns.
const IMU_FACTOR_COLUMNS: usize = FORECAST_FACTOR_COLUMNS + 4;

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

/// Constraint cadence candidate for the current interval. Persist only on success.
struct ConstraintSchedule {
    intervals: u16,
    due: bool,
    valid_duration: [f32; 2],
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
    #[cfg(feature = "schmidt-turn")]
    schmidt_turn: Option<SchmidtTurnState>,
    epoch_s: f64,
    phase: Phase,
    last_gnss_stamp_s: Option<f64>,
    intervals_since_pseudo: u16,
    pseudo_valid_duration_s: [f32; 2],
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
            #[cfg(feature = "schmidt-turn")]
            schmidt_turn: config.schmidt_turn.map(SchmidtTurnState::new),
            epoch_s,
            phase: Phase::CoarseAlignment,
            last_gnss_stamp_s: None,
            intervals_since_pseudo: 0,
            pseudo_valid_duration_s: [0.; 2],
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
        self.flush_covariance(
            batch,
            &mut covariance,
            #[cfg(feature = "schmidt-turn")]
            None,
        )?;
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

    /// Startup can consume the unused remainder of a physical input aperture.
    /// Its noise is still the variance of the original measured mean. This is
    /// crate-private: general subdivision needs retained shared-noise factors.
    pub(crate) fn step_with_aperture(
        &mut self,
        interval: ImuInterval,
        mut observations: Observations,
        measured_aperture_s: f32,
    ) -> Result<StepReport, FilterError> {
        let (dt, gnss_epoch_offset) =
            self.validate_aperture(interval, observations.gnss, measured_aperture_s)?;
        let schedule = self.constraint_schedule(observations.constraints, dt)?;
        if !schedule.due {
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
            return self.advance_prediction_batch(interval, dt, stride, schedule);
        }

        // Materialize any preceding unobserved batch before conditioning the
        // current physical aperture. Hold both as local candidates until commit.
        let mut forecast;
        #[cfg(feature = "schmidt-turn")]
        let mut schmidt_candidate = self.schmidt_turn;
        let prior = if let Some(batch) = &self.pending_covariance {
            forecast = DenseCovariance(Matrix::zeros());
            self.flush_covariance(
                batch,
                &mut forecast,
                #[cfg(feature = "schmidt-turn")]
                Some(&mut schmidt_candidate),
            )?;
            &forecast
        } else {
            &self.covariance
        };
        // Borrow large successful payloads in their return storage instead of
        // introducing additional matrix-sized locals on the embedded stack.
        let prediction_storage = Prediction::new(&self.state, interval.input, dt);
        let prediction = prediction_storage.as_ref().map_err(|error| *error)?;
        #[cfg(feature = "schmidt-turn")]
        let direct_axis = schmidt_candidate
            .as_ref()
            .filter(|state| state.needs_direct_moments(observations));
        let correction_storage = self.condition(
            prior,
            prediction,
            observations,
            gnss_epoch_offset,
            measured_aperture_s,
            schedule.valid_duration,
            #[cfg(feature = "schmidt-turn")]
            direct_axis,
        );
        let correction = correction_storage.as_ref().map_err(|error| *error)?;
        #[cfg(feature = "schmidt-turn")]
        if let Some(state) = &mut schmidt_candidate {
            if let Some(cross) = &correction.turn_axis_cross {
                state.update_axis_cross(cross);
            } else {
                *state = state.forecast(prediction)?;
            }
        }
        let candidate = prediction.end.inject(&correction.estimate.delta)?;
        // Commit only after all state and factor calculations succeed.
        self.state = candidate;
        self.covariance = correction.estimate.covariance;
        #[cfg(feature = "schmidt-turn")]
        {
            self.schmidt_turn = schmidt_candidate;
        }
        self.pending_covariance = None;
        self.epoch_s = interval.end_s;
        self.commit_schedule(schedule);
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

    #[inline(always)]
    fn validate_aperture(
        &self,
        interval: ImuInterval,
        gnss: Option<GnssObservation>,
        measured_aperture_s: f32,
    ) -> Result<(f32, Option<f32>), FilterError> {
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
        let gnss_epoch_offset = if let Some(g) = gnss {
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
        Ok((dt, gnss_epoch_offset))
    }

    #[inline(always)]
    fn constraint_schedule(
        &self,
        validity: ConstraintValidity,
        dt: f32,
    ) -> Result<ConstraintSchedule, FilterError> {
        // Track only elapsed eligible time. The skipped samples contribute no
        // constraint residual, Jacobian or additional covariance factor.
        let intervals = self.intervals_since_pseudo + 1;
        let pseudo_due = intervals == self.config.pseudo_measurement_stride.get();
        let valid = [validity.rear_axle, validity.gyro_turn];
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
        Ok(ConstraintSchedule {
            intervals,
            due: pseudo_due,
            valid_duration,
        })
    }

    #[inline(always)]
    fn commit_schedule(&mut self, schedule: ConstraintSchedule) {
        self.intervals_since_pseudo = if schedule.due { 0 } else { schedule.intervals };
        self.pseudo_valid_duration_s = if schedule.due {
            [0.; 2]
        } else {
            schedule.valid_duration
        };
    }

    // Keep prediction-only batch storage outside the aided-update frame.
    #[inline(never)]
    fn advance_prediction_batch(
        &mut self,
        interval: ImuInterval,
        dt: f32,
        stride: u16,
        schedule: ConstraintSchedule,
    ) -> Result<StepReport, FilterError> {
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
            #[cfg(feature = "schmidt-turn")]
            let mut schmidt_candidate = self.schmidt_turn;
            self.flush_covariance(
                &batch,
                &mut candidate_covariance,
                #[cfg(feature = "schmidt-turn")]
                Some(&mut schmidt_candidate),
            )?;
            self.covariance = candidate_covariance;
            #[cfg(feature = "schmidt-turn")]
            {
                self.schmidt_turn = schmidt_candidate;
            }
            self.pending_covariance = None;
        } else {
            self.pending_covariance = Some(batch);
        }
        self.state = candidate;
        self.epoch_s = interval.end_s;
        self.commit_schedule(schedule);
        Ok(StepReport {
            epoch_s: interval.end_s,
            diagnostics: UpdateDiagnostics::default(),
            timing_rejected: false,
            correction: ErrorState::zeros(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                    #[cfg(feature = "schmidt-turn")]
                    None,
                )
                .unwrap();
            let mut candidate = DenseCovariance(Matrix::zeros());
            filter
                .flush_covariance(
                    &batch,
                    &mut candidate,
                    #[cfg(feature = "schmidt-turn")]
                    None,
                )
                .unwrap();
            assert_eq!(candidate.0, reference.estimate.covariance.0);
            assert_eq!(filter.covariance().to_covariance(), prior);
        }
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
                    #[cfg(feature = "schmidt-turn")]
                    None,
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
                    #[cfg(feature = "schmidt-turn")]
                    None,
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

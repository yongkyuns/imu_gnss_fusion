//! One physical aperture, one common covariance factor, one correction.

use super::config::{ConfigError, FilterConfig, MeasurementCovariance};
use super::covariance::{NumericalError, Udu};
use super::estimation::{
    self, InnovationHistory, MeasurementKind, ObservationBlock, ScalarConditioner,
    UpdateDiagnostics,
};
use super::geodetic::{EARTH_RATE, Ecef, Mat3, Ned, Position};
use super::measurement::{self, Model};
use super::prediction::{ImuInput, Prediction};
use super::state::{ErrorState, ModelError, NominalState};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)] // Tests or unified dependencies can also link std.
use stack_algebra::Float as _;
use stack_algebra::robotics::{Rotation, Vector3};
use stack_algebra::{MapMut, Matrix, MatrixWrite, Vector, eye};

/// Maximum common factor: prior21 + IMU6 + four Gauss nodes*latent7 + receiver6
/// + constraint4. None of these temporary noise coordinates are filter states.
pub const FACTOR_COLUMNS: usize = 65;
// Without a receiver fix there are two quadrature nodes, four constraint
// rows, and no receiver-noise columns.
const IMU_FACTOR_COLUMNS: usize = 21 + 6 + 2 * 7 + 4;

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

/// Receiver PVT at one timestamp, before the estimated GNSS-to-IMU time offset.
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
    /// The linearized delay correction would leave this input aperture. That
    /// receiver block was omitted and the same prior recomputed without it.
    pub timing_rejected: bool,
    pub correction: ErrorState,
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
    covariance: Udu<21>,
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
        config.validate().map_err(FilterError::Config)?;
        state.validate()?;
        if !epoch_s.is_finite() {
            return Err(FilterError::InvalidEpoch);
        }
        Ok(Self {
            config,
            state,
            covariance: prior,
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
    pub fn covariance(&self) -> &Udu<21> {
        &self.covariance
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
        // Borrow large successful payloads in their return storage instead of
        // introducing additional matrix-sized locals on the embedded stack.
        let prediction_storage = Prediction::new(&self.state, interval.input, dt);
        let prediction = prediction_storage.as_ref().map_err(|error| *error)?;
        let gnss_offset = if let Some(g) = observations.gnss {
            if !g.stamp_s.is_finite()
                || !g.position_e.is_finite()
                || (g.velocity_projection.dimensions() > 0 && !g.velocity_e.is_finite())
            {
                return Err(FilterError::InvalidObservation);
            }
            if self.last_gnss_stamp_s.is_some_and(|last| g.stamp_s <= last) {
                return Err(FilterError::DuplicateObservation);
            }
            let offset = g.stamp_s - f64::from(self.state.delay_s) - interval.start_s;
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

        let mut correction_storage = self.condition(
            prediction,
            observations,
            gnss_offset,
            measured_aperture_s,
            valid_duration,
        );
        let mut correction = correction_storage.as_mut().map_err(|error| *error)?;
        let mut timing_rejected = false;
        if let Some(offset) = gnss_offset {
            let corrected_offset = offset - correction.estimate.delta[18];
            let receiver_accepted = correction.diagnostics.blocks[..2]
                .iter()
                .any(|b| b.accepted);
            if receiver_accepted && !(0.0..=dt).contains(&corrected_offset) {
                // Fixed-prior retry, not a second conditioning of the first posterior.
                correction_storage = self.condition(
                    prediction,
                    Observations {
                        gnss: None,
                        ..observations
                    },
                    None,
                    measured_aperture_s,
                    valid_duration,
                );
                correction = correction_storage.as_mut().map_err(|error| *error)?;
                timing_rejected = true;
            }
        }
        let candidate = prediction.end.inject(&correction.estimate.delta)?;
        // Commit only after all state and factor calculations succeed.
        self.state = candidate;
        self.covariance = correction.estimate.covariance;
        self.epoch_s = interval.end_s;
        self.intervals_since_pseudo = if pseudo_due { 0 } else { intervals };
        self.pseudo_valid_duration_s = if pseudo_due { [0.; 2] } else { valid_duration };
        if let Some(g) = observations.gnss {
            self.last_gnss_stamp_s = Some(g.stamp_s);
        }
        Ok(StepReport {
            epoch_s: self.epoch_s,
            diagnostics: correction.diagnostics,
            timing_rejected,
            correction: correction.estimate.delta,
        })
    }

    fn condition(
        &self,
        prediction: &Prediction,
        observations: Observations,
        gnss_offset: Option<f32>,
        measured_aperture_s: f32,
        pseudo_valid_duration_s: [f32; 2],
    ) -> Result<estimation::Correction<0>, FilterError> {
        if observations.gnss.is_some() {
            self.condition_with_capacity::<FACTOR_COLUMNS>(
                prediction,
                observations,
                gnss_offset,
                measured_aperture_s,
                pseudo_valid_duration_s,
            )
        } else {
            self.condition_with_capacity::<IMU_FACTOR_COLUMNS>(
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
        prediction: &Prediction,
        observations: Observations,
        gnss_offset: Option<f32>,
        measured_aperture_s: f32,
        pseudo_valid_duration_s: [f32; 2],
    ) -> Result<estimation::Correction<0>, FilterError> {
        let mut update = ScalarConditioner::<C>::new(self.config.calibration.considered());
        let prior = self.covariance.square_root();
        let white = self.config.noise.imu.factor();
        let mean_scale = 1.0 / measured_aperture_s.sqrt();
        prediction.propagate_factors(&prior, &white, &mut update.error);
        for row in update.error.rows_mut().take(9) {
            for value in &mut row[21..27] {
                *value *= mean_scale;
            }
        }
        let midpoint = prediction.state_at(prediction.dt * 0.5)?;
        let latent = LatentQuadrature::new(prediction, &midpoint, &self.config, gnss_offset);
        latent.fill_error(prediction.dt, &mut update);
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
            prior: &prior,
            white: &white,
            mean_scale,
            pseudo_valid_duration_s,
            latent: &latent,
            rear_column,
            turn_column,
            receiver_column,
        };
        if let (Some(gnss), Some(offset)) = (observations.gnss, gnss_offset) {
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
                &(),
            )?;
        }
        Ok(update.finish()?)
    }

    // The receiver model is evaluated once. Build and gate one physical block
    // at a time; retain only its prepared innovations for subsequent blocks.
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::op_ref)]
    fn condition_receiver<const C: usize>(
        &self,
        update: &mut ScalarConditioner<C>,
        prediction: &Prediction,
        midpoint: &NominalState,
        sources: &ApertureSources<'_>,
        gnss: GnssObservation,
        offset: f32,
        validity: ConstraintValidity,
    ) -> Result<(), FilterError> {
        let dense = prediction.dense(offset)?;
        let mut instantaneous =
            measurement::gnss(&dense.state, prediction.input, &self.config.geometry);
        let mut model = Prediction::transport_gnss(&dense, &instantaneous);
        gnss.velocity_projection.apply(&mut model);
        gnss.velocity_projection.apply(&mut instantaneous);
        let mut local_h = instantaneous.h;
        let timing_derivative = &local_h * &dense.time_derivative;
        for (row, derivative) in timing_derivative.iter().enumerate() {
            local_h[(row, 18)] -= derivative;
        }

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
            update.update(&mut velocity, MeasurementKind::GnssVelocity, gate, &())?;
        }

        let mut position = ObservationBlock::<C, 3>::zero(3);
        for row in 0..3 {
            position.residual[row] = (gnss.position_e[row] - model.value[row]) as f32;
        }
        sources.fill_block(&mut position, &model, 0, &local_h, offset, false);
        add_block_noise(&mut position, &noise, 0, sources.receiver_column, 1.0);
        update.update(
            &mut position,
            MeasurementKind::GnssPosition,
            gates[MeasurementKind::GnssPosition.index()],
            &velocity,
        )?;
        self.condition_constraints(
            update,
            prediction,
            midpoint,
            sources,
            validity,
            &(&velocity, &position),
        )
    }

    #[inline(never)]
    fn condition_constraints<const C: usize>(
        &self,
        update: &mut ScalarConditioner<C>,
        prediction: &Prediction,
        midpoint: &NominalState,
        sources: &ApertureSources<'_>,
        validity: ConstraintValidity,
        history: &impl InnovationHistory,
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
            prediction.dt.sqrt()
                * (prediction.dt / sources.pseudo_valid_duration_s[family]).sqrt()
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
                &mut turn,
                MeasurementKind::GyroTurn,
                gates[MeasurementKind::GyroTurn.index()],
                history,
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
                &mut rear,
                MeasurementKind::RearAxleVelocity,
                gates[MeasurementKind::RearAxleVelocity.index()],
                &(history, &turn),
            )?;
        }
        Ok(())
    }
}

/// Immutable source maps, shared by every physical measurement of one aperture.
struct ApertureSources<'a> {
    prior: &'a Matrix<21, 21>,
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
            self.prior.upper_triangular().premul_into(
                &h,
                &mut MapMut::<1, 21, _>::from_slice(&mut destination[..21])
                    .expect("prior columns fit"),
            );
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

    fn basis(&self) -> (ErrorState, ErrorState, ErrorState) {
        let mut b = ErrorState::zeros();
        let mut ab = ErrorState::zeros();
        let mut aab = ErrorState::zeros();
        for row in 0..3 {
            b[9 + row] = self.bias_clock[row];
            b[12 + row] = self.bias_clock[3 + row];
            ab[3 + row] = self.acceleration[row];
            ab[6 + row] = self.angular_rate[row];
            aab[row] = self.acceleration[row];
            aab[3 + row] = self.acceleration_rate[row];
            aab[6 + row] = self.angular_rate_rate[row];
        }
        b[18] = self.bias_clock[6];
        (b, ab, aab)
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
        gnss_offset: Option<f32>,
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
            let split = gnss_offset.unwrap_or(prediction.dt);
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

    fn fill_error<const C: usize>(&self, dt: f32, update: &mut ScalarConditioner<C>) {
        for (source, response) in self.responses[..self.source_count].iter().enumerate() {
            let (b, ab, aab) = response.basis();
            for (node, &(impulse, scale)) in self.nodes[..self.node_count].iter().enumerate() {
                let remaining = dt - impulse;
                let column = 27 + node * self.source_count + source;
                for row in 0..21 {
                    update.error[(row, column)] = scale
                        * (b[row] + remaining * ab[row] + 0.5 * remaining * remaining * aab[row]);
                }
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
        for (source, response) in self.responses[..self.source_count].iter().enumerate() {
            let (b, ab, aab) = response.basis();
            for (node, &(impulse, scale)) in self.nodes[..self.node_count].iter().enumerate() {
                if impulse > epoch {
                    continue;
                }
                let span = epoch - impulse;
                let column = 27 + node * self.source_count + source;
                let direction = if integrated {
                    ErrorState::from_fn(|k, _| span * b[k] + 0.5 * span * span * ab[k])
                } else {
                    ErrorState::from_fn(|k, _| b[k] + span * ab[k] + 0.5 * span * span * aab[k])
                };
                for row in 0..block.rows {
                    let observation = h.block::<1, 21>(first + row, 0).expect("observation axis");
                    block.factor[(row, column)] = scale * (observation * direction)[0];
                }
            }
        }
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
                .condition(&prediction, observations, None, 0.01, [0.01; 2])
                .unwrap();
            let full = filter
                .condition_with_capacity::<FACTOR_COLUMNS>(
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

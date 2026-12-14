//! Raw IMU prediction, accumulated vehicle constraints and joint correction.

use super::accumulation::{Accumulation, NavigationCovariance, PROCESS_NAV_INDICES};
use super::config::{ConfigError, FilterConfig, MeasurementCovariance};
use super::covariance::{NumericalError, Udu};
use super::estimation::{self, JointFactor, MeasurementKind, UpdateDiagnostics};
use super::math::{EARTH_RATE, Ecef, IDENTITY3, Mat3, Ned, Position, Rotation, Vector3};
use super::measurement::{self, Model};
use super::prediction::{ImuInput, Prediction};
use super::state::{ErrorState, ModelError, NominalState};
use stack_algebra::{MapMut, Matrix, MatrixWrite, Vector, matmul_view_into, matvec_view};

/// Joint prior25, accumulated process20, current IMU6, four Gauss nodes*7,
/// independent constraints4 and receiver6. Pending integrals are temporary
/// observation accumulators, not additional physical navigation states.
pub const FACTOR_COLUMNS: usize = 89;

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
            Self::Ecef => IDENTITY3,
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
        if self.dimensions() == 0 {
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
        let h = Matrix::from_view(&model.h.block_at::<3, 21, 3, 0>());
        let d = Matrix::from_view(&model.d.block_at::<3, 6, 3, 0>());
        *model.value.segment_mut_at::<3, 3>() = (projection * velocity).cast::<f64>();
        matmul_view_into(&projection, &h, &mut model.h.block_mut_at::<3, 21, 3, 0>());
        matmul_view_into(&projection, &d, &mut model.d.block_mut_at::<3, 6, 3, 0>());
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
    accumulation: Accumulation,
    intervals_since_pseudo: u16,
    epoch_s: f64,
    phase: Phase,
    last_gnss_stamp_s: Option<f64>,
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
            accumulation: Accumulation::new(&prior),
            intervals_since_pseudo: 0,
            epoch_s,
            phase: Phase::CoarseAlignment,
            last_gnss_stamp_s: None,
        })
    }

    pub fn state(&self) -> &NominalState {
        &self.state
    }
    pub fn covariance(&self) -> NavigationCovariance<'_> {
        self.accumulation.covariance()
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
        observations: Observations,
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

        let intervals = self.intervals_since_pseudo + 1;
        let pseudo_due = intervals == self.config.pseudo_measurement_stride.get();
        // A single unpublished output is reused by a timing retry. Returning
        // the complete accumulation through Result would copy a large payload.
        let mut trial = TrialStep {
            accumulation: Accumulation::zero(),
            correction: ErrorState::zeros(),
            diagnostics: UpdateDiagnostics::default(),
        };
        self.advance(
            prediction,
            observations,
            gnss_offset,
            measured_aperture_s,
            pseudo_due,
            &mut trial,
        )?;
        let mut timing_rejected = false;
        if let Some(offset) = gnss_offset {
            let corrected_offset = offset - trial.correction[18];
            let receiver_accepted = trial.diagnostics.blocks[..2].iter().any(|b| b.accepted);
            if receiver_accepted && !(0.0..=dt).contains(&corrected_offset) {
                // Recompute from the same prior, including the pending integral.
                self.advance(
                    prediction,
                    Observations {
                        gnss: None,
                        ..observations
                    },
                    None,
                    measured_aperture_s,
                    pseudo_due,
                    &mut trial,
                )?;
                timing_rejected = true;
            }
        }
        let candidate = prediction.end.inject(&trial.correction)?;
        // The complete accumulation and schedule share the state transaction.
        self.state = candidate;
        self.accumulation = trial.accumulation;
        self.intervals_since_pseudo = if pseudo_due { 0 } else { intervals };
        self.epoch_s = interval.end_s;
        if let Some(g) = observations.gnss {
            self.last_gnss_stamp_s = Some(g.stamp_s);
        }
        Ok(StepReport {
            epoch_s: self.epoch_s,
            diagnostics: trial.diagnostics,
            timing_rejected,
            correction: trial.correction,
        })
    }

    /// Keep block-start uncertainty separate from new process noise. The latter
    /// has sixteen driven navigation coordinates and four pending integrals.
    fn advance(
        &self,
        prediction: &Prediction,
        observations: Observations,
        gnss_offset: Option<f32>,
        measured_aperture_s: f32,
        pseudo_due: bool,
        trial: &mut TrialStep,
    ) -> Result<(), FilterError> {
        let mut joint = JointFactor::<FACTOR_COLUMNS, 25>::zero();
        let prior = &self.accumulation.prior;
        let process = self.accumulation.process.square_root();
        let white = self.config.noise.imu.factor();
        let mean_scale = 1.0 / crate::float::sqrtf(measured_aperture_s);
        let valid = [
            observations.constraints.rear_axle,
            observations.constraints.gyro_turn,
        ];
        let mut constraints = if valid.iter().any(|x| *x) {
            prediction.integrated_constraints(&self.config.geometry)
        } else {
            Model::zero()
        };
        for axis in 0..4 {
            if !valid[axis / 2] {
                constraints.value[axis] = 0.;
                for col in 0..21 {
                    constraints.h[(axis, col)] = 0.;
                }
                for col in 0..6 {
                    constraints.d[(axis, col)] = 0.;
                }
            }
        }
        let integral = Vector::<4>::from_fn(|axis, _| {
            if valid[axis / 2] {
                self.accumulation.integral[axis] + constraints.value[axis] as f32
            } else {
                0.
            }
        });

        // Pending observations never drive navigation dynamics. Their four
        // conditional prior columns therefore stay absent from navigation rows.
        matmul_view_into(
            &prediction.transition.block_at::<9, 15, 0, 0>(),
            &prior.block_at::<15, 21, 4, 4>(),
            &mut joint.error.block_mut_at::<9, 21, 4, 4>(),
        );
        joint
            .error
            .block_mut_at::<12, 21, 13, 4>()
            .copy_from(&prior.block_at::<12, 21, 13, 4>());
        matmul_view_into(
            &constraints.h,
            &prior.block_at::<21, 21, 4, 4>(),
            &mut joint.error.block_mut_at::<4, 21, 0, 4>(),
        );
        for axis in 0..4 {
            if valid[axis / 2] {
                for c in 0..25 {
                    joint.error[(axis, c)] += prior[(axis, c)];
                }
            }
        }

        // All previous state/integral cross-covariances remain in these columns.
        matmul_view_into(
            &prediction.transition.block_at::<9, 15, 0, 0>(),
            &process.block_at::<15, 20, 4, 0>(),
            &mut joint.error.block_mut_at::<9, 20, 4, 25>(),
        );
        for (i, &nav) in PROCESS_NAV_INDICES.iter().enumerate().skip(9) {
            for c in 0..20 {
                joint.error[(4 + nav, 25 + c)] = process[(4 + i, c)];
            }
        }
        let h_process = Matrix::<4, 16>::from_fn(|r, c| constraints.h[(r, PROCESS_NAV_INDICES[c])]);
        matmul_view_into(
            &h_process,
            &process.block_at::<16, 20, 4, 0>(),
            &mut joint.error.block_mut_at::<4, 20, 0, 25>(),
        );
        for axis in 0..4 {
            if valid[axis / 2] {
                for c in 0..20 {
                    joint.error[(axis, 25 + c)] += process[(axis, c)];
                }
            }
        }
        white.upper_triangular().premul_into(
            &prediction.input_jacobian.block_at::<9, 6, 0, 0>(),
            &mut joint.error.block_mut_at::<9, 6, 4, 45>(),
        );
        white.upper_triangular().premul_into(
            &constraints.d,
            &mut joint.error.block_mut_at::<4, 6, 0, 45>(),
        );
        for row in joint.error.rows_mut().take(13) {
            for value in &mut row[45..51] {
                *value *= mean_scale;
            }
        }
        joint.columns = 51;
        let mut constraint_rows = [None; 4];
        if pseudo_due {
            for axis in 0..4 {
                if valid[axis / 2] {
                    let row = joint.rows;
                    constraint_rows[axis] = Some(row);
                    joint.residual[row] = -integral[axis];
                    joint.kinds[row] = if axis < 2 {
                        MeasurementKind::RearAxleVelocity
                    } else {
                        MeasurementKind::GyroTurn
                    };
                    joint.rows += 1;
                }
            }
        }
        let mut gnss_rows = [None; 6];
        let mut gnss_local_h = Matrix::<6, 21>::zeros();
        if let (Some(gnss), Some(offset)) = (observations.gnss, gnss_offset) {
            let dense = prediction.dense(offset)?;
            let mut model = prediction.gnss_from_dense(&dense, &self.config.geometry);
            gnss.velocity_projection.apply(&mut model);
            let projection = gnss.velocity_projection.matrix();
            let velocity = if gnss.velocity_projection.dimensions() > 0 {
                projection * gnss.velocity_e.as_vector()
            } else {
                Vector::zeros()
            };
            for axis in 0..3 + gnss.velocity_projection.dimensions() {
                let row = joint.rows;
                gnss_rows[axis] = Some(row);
                joint.residual[row] = if axis < 3 {
                    (gnss.position_e[axis] - model.value[axis]) as f32
                } else {
                    velocity[axis - 3] - model.value[axis] as f32
                };
                joint.kinds[row] = if axis < 3 {
                    MeasurementKind::GnssPosition
                } else {
                    MeasurementKind::GnssVelocity
                };
                let h = model.h.block::<1, 21>(axis, 0).expect("receiver row");
                let h_process =
                    Matrix::<1, 16>::from_fn(|_, c| model.h[(axis, PROCESS_NAV_INDICES[c])]);
                let d = model.d.block::<1, 6>(axis, 0).expect("receiver row");
                let destination = joint.observation.row_mut(row);
                matmul_view_into(
                    &h,
                    &prior.block_at::<21, 25, 4, 0>(),
                    &mut MapMut::<1, 25, _>::from_slice(&mut destination[..25])
                        .expect("prior columns"),
                );
                matmul_view_into(
                    &h_process,
                    &process.block_at::<16, 20, 4, 0>(),
                    &mut MapMut::<1, 20, _>::from_slice(&mut destination[25..45])
                        .expect("process columns"),
                );
                white.upper_triangular().premul_into(
                    &d,
                    &mut MapMut::<1, 6, _>::from_slice(&mut destination[45..51])
                        .expect("IMU columns"),
                );
                for value in &mut destination[45..51] {
                    *value *= mean_scale;
                }
                joint.rows += 1;
            }
            let mut instantaneous =
                measurement::gnss(&dense.state, prediction.input, &self.config.geometry);
            gnss.velocity_projection.apply(&mut instantaneous);
            gnss_local_h = instantaneous.h;
            let timing_derivative = gnss_local_h.matvec(&dense.time_derivative);
            for (row, derivative) in timing_derivative.iter().enumerate() {
                gnss_local_h[(row, 18)] -= derivative;
            }
        }
        append_latent(
            &mut joint,
            prediction,
            &self.config,
            valid,
            gnss_rows,
            gnss_offset,
            gnss_local_h,
        )?;
        // Include the actual independent constraint error at every raw step.
        // It separates integral directions that can otherwise be exact linear
        // combinations of driven navigation errors in stationary motion.
        for (family, factor) in [
            self.config.noise.rear_axle.factor(),
            self.config.noise.gyro_turn.factor(),
        ]
        .into_iter()
        .enumerate()
        {
            if valid[family] {
                let scale = crate::float::sqrtf(prediction.dt);
                for axis in 0..2 {
                    for c in 0..2 {
                        joint.error[(family * 2 + axis, joint.columns + c)] =
                            factor[(axis, c)] * scale;
                    }
                }
                joint.columns += 2;
            }
        }
        if joint.rows == 0 {
            // Only the new-noise part is compressed at the raw sample rate.
            // There are twenty old process columns, six raw IMU columns and
            // fourteen latent and four constraint columns; the full prior is not refactored.
            trial
                .accumulation
                .accumulate(&joint.error, joint.columns, integral)?;
            trial.correction = ErrorState::zeros();
            trial.diagnostics = UpdateDiagnostics::default();
            return Ok(());
        }
        if let Some(gnss) = observations.gnss {
            let factor = gnss.covariance.factor();
            for axis in 0..6 {
                if let Some(row) = gnss_rows[axis] {
                    for c in 0..6 {
                        joint.observation[(row, joint.columns + c)] = factor[(axis, c)];
                    }
                }
            }
            joint.columns += 6;
        }
        for (axis, selected) in constraint_rows.iter().enumerate() {
            if let Some(row) = *selected {
                joint.observation.row_mut(row)[..joint.columns]
                    .copy_from_slice(&joint.error.row(axis)[..joint.columns]);
            }
        }
        let mut gates = self.config.gates.limits();
        if observations
            .gnss
            .is_some_and(|g| g.velocity_projection.dimensions() == 2)
        {
            gates[1] = self.config.gates.gnss_horizontal_velocity;
        }
        let clear = [pseudo_due; 4];
        let mut result = estimation::Correction::zero();
        estimation::condition_accumulated_into(
            &mut joint,
            gates.map(Some),
            &self.config.calibration.considered(),
            clear,
            &mut result,
        )?;
        let correction = *result.estimate.delta.segment_at::<21, 4>();
        let integral = Vector::from_fn(|i, _| {
            if clear[i] {
                0.
            } else {
                integral[i] + result.estimate.delta[i]
            }
        });
        trial
            .accumulation
            .rebase(&result.estimate.covariance, integral)?;
        trial.correction = correction;
        trial.diagnostics = result.diagnostics;
        Ok(())
    }
}

struct TrialStep {
    accumulation: Accumulation,
    correction: ErrorState,
    diagnostics: UpdateDiagnostics,
}

/// Positive second-order frozen-system quadrature. Partitioning at the receiver
/// epoch preserves the clock/bias chronology and every shared latent column.
/// Keep its matrix scratch separate from the correction workspace on Cortex-M.
#[inline(never)]
fn append_latent(
    joint: &mut JointFactor<FACTOR_COLUMNS, 25>,
    prediction: &Prediction,
    config: &FilterConfig,
    valid: [bool; 2],
    gnss_rows: [Option<usize>; 6],
    gnss_offset: Option<f32>,
    gnss_h: Matrix<6, 21>,
) -> Result<(), FilterError> {
    let intensity = config.noise.bias_clock.factor();
    let mut sources = [0; 7];
    let mut source_count = 0;
    for column in 0..7 {
        if intensity[(column, column)] != 0.0 {
            sources[source_count] = column;
            source_count += 1;
        }
    }
    if source_count == 0 {
        return Ok(());
    }
    let midpoint = prediction.state_at(prediction.dt * 0.5)?;
    let has_constraints = valid.iter().any(|x| *x);
    let h = if has_constraints {
        measurement::constraints(&midpoint, prediction.input, &config.geometry).h
    } else {
        Matrix::zeros()
    };
    let mut b = Matrix::<21, 7>::zeros();
    b.block_mut_at::<6, 7, 9, 0>()
        .copy_from(&intensity.block_at::<6, 7, 0, 0>());
    b.block_mut_at::<1, 7, 18, 0>()
        .copy_from(&intensity.block_at::<1, 7, 6, 0>());
    // The injected correction and clock rows make A*B and A^2*B sparse.
    // The gravity-gradient block multiplies exact zero in these products.
    let force = midpoint
        .q_es
        .rotate(prediction.input.specific_force + midpoint.b_f);
    let mut ab = Matrix::<21, 7>::zeros();
    let mut aab = Matrix::<21, 7>::zeros();
    for &column in &sources[..source_count] {
        let acceleration = midpoint.q_es.rotate(Vector3::from_array([
            intensity[(0, column)],
            intensity[(1, column)],
            intensity[(2, column)],
        ]));
        let angular_rate = midpoint.q_es.rotate(Vector3::from_array([
            intensity[(3, column)],
            intensity[(4, column)],
            intensity[(5, column)],
        ]));
        let coriolis = EARTH_RATE.cross(&acceleration);
        let attitude_acceleration = force.cross(&angular_rate);
        let earth_rotation = EARTH_RATE.cross(&angular_rate);
        for row in 0..3 {
            ab[(3 + row, column)] = acceleration[row];
            ab[(6 + row, column)] = angular_rate[row];
            aab[(row, column)] = acceleration[row];
            aab[(3 + row, column)] = -2.0 * coriolis[row] - attitude_acceleration[row];
            aab[(6 + row, column)] = -earth_rotation[row];
        }
    }
    let split = gnss_offset.unwrap_or(prediction.dt);
    for (lo, hi) in [(0.0, split), (split, prediction.dt)] {
        if hi <= lo {
            continue;
        }
        let scale = crate::float::sqrtf((hi - lo) * 0.5);
        for node in [0.211_324_87_f32, 0.788_675_1_f32] {
            let impulse = lo + node * (hi - lo);
            let remaining = prediction.dt - impulse;
            for (source, &c) in sources[..source_count].iter().enumerate() {
                let column = joint.columns + source;
                for r in 0..21 {
                    joint.error[(4 + r, column)] = scale
                        * (b[(r, c)]
                            + remaining * ab[(r, c)]
                            + 0.5 * remaining * remaining * aab[(r, c)]);
                }
                if has_constraints {
                    let integral = Vector::<21>::from_fn(|k, _| {
                        remaining * b[(k, c)] + 0.5 * remaining * remaining * ab[(k, c)]
                    });
                    for axis in 0..4 {
                        if valid[axis / 2] {
                            let observation =
                                h.block::<1, 21>(axis, 0).expect("constraint row exists");
                            joint.error[(axis, column)] =
                                scale * matvec_view(&observation, &integral)[0];
                        }
                    }
                }
                if let Some(epoch) = gnss_offset
                    && impulse <= epoch
                {
                    let span = epoch - impulse;
                    let at_epoch = Vector::<21>::from_fn(|k, _| {
                        b[(k, c)] + span * ab[(k, c)] + 0.5 * span * span * aab[(k, c)]
                    });
                    for (axis, &selected) in gnss_rows.iter().enumerate() {
                        if let Some(row) = selected {
                            let observation =
                                gnss_h.block::<1, 21>(axis, 0).expect("receiver row exists");
                            joint.observation[(row, column)] =
                                scale * matvec_view(&observation, &at_epoch)[0];
                        }
                    }
                }
            }
            joint.columns += source_count;
        }
    }
    Ok(())
}

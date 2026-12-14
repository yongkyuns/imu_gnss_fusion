//! One physical aperture, one common covariance factor, one correction.

use super::config::{ConfigError, FilterConfig, MeasurementCovariance};
use super::covariance::{NumericalError, Udu};
use super::estimation::{self, JointFactor, MeasurementKind, UpdateDiagnostics};
use super::math::{EARTH_RATE, Ecef, IDENTITY3, Mat3, Ned, Position, Rotation, Vector3};
use super::measurement::{self, Model};
use super::prediction::{ImuInput, Prediction};
use super::state::{ErrorState, ModelError, NominalState};
use stack_algebra::{MapMut, Matrix, MatrixWrite, Vector};

/// Maximum common factor: prior21 + IMU6 + four Gauss nodes*latent7 + receiver6
/// + constraint4. None of these temporary noise coordinates are filter states.
pub const FACTOR_COLUMNS: usize = 65;
// Without a receiver fix there are two quadrature nodes, four constraint
// rows, and no receiver-noise columns.
const IMU_FACTOR_COLUMNS: usize = 21 + 6 + 2 * 7 + 4;
const IMU_OBSERVATION_ROWS: usize = 4;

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

        let mut correction_storage =
            self.condition(prediction, observations, gnss_offset, measured_aperture_s);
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
    ) -> Result<estimation::Correction<0>, FilterError> {
        if observations.gnss.is_some() {
            self.condition_with_capacity::<FACTOR_COLUMNS, { estimation::MAX_JOINT_ROWS }>(
                prediction,
                observations,
                gnss_offset,
                measured_aperture_s,
            )
        } else {
            self.condition_with_capacity::<IMU_FACTOR_COLUMNS, IMU_OBSERVATION_ROWS>(
                prediction,
                observations,
                None,
                measured_aperture_s,
            )
        }
    }

    // Keep the large receiver workspace out of the common IMU-only stack frame.
    #[inline(never)]
    #[expect(
        clippy::op_ref,
        reason = "borrow large Copy matrices to avoid transient input storage"
    )]
    fn condition_with_capacity<const C: usize, const R: usize>(
        &self,
        prediction: &Prediction,
        observations: Observations,
        gnss_offset: Option<f32>,
        measured_aperture_s: f32,
    ) -> Result<estimation::Correction<0>, FilterError> {
        let mut joint = JointFactor::<C, R>::zero();
        let prior = self.covariance.square_root();
        let white = self.config.noise.imu.factor();
        let mean_scale = 1.0 / crate::float::sqrtf(measured_aperture_s);
        // Only position, velocity and attitude evolve in the deterministic
        // transition. Preserve every prior column, including correlations with
        // calibration states, while copying the twelve identity rows directly.
        prediction.propagate_factors(&prior, &white, &mut joint.error);
        // JointFactor starts at zero; the remaining IMU-input rows stay zero.
        for row in joint.error.rows_mut().take(9) {
            for value in &mut row[21..27] {
                *value *= mean_scale;
            }
        }
        joint.columns = 27;
        let constraints =
            if observations.constraints.rear_axle || observations.constraints.gyro_turn {
                prediction.integrated_constraints_selected(
                    &self.config.geometry,
                    observations.constraints.rear_axle,
                    observations.constraints.gyro_turn,
                )
            } else {
                Model::zero()
            };
        let mut constraint_rows = [None; 4];
        for (valid, first, kind) in [
            (
                observations.constraints.rear_axle,
                0,
                MeasurementKind::RearAxleVelocity,
            ),
            (
                observations.constraints.gyro_turn,
                2,
                MeasurementKind::GyroTurn,
            ),
        ] {
            if valid {
                for axis in first..first + 2 {
                    let row = append_row(
                        &mut joint,
                        &constraints,
                        axis,
                        -constraints.value[axis] as f32,
                        kind,
                        &prior,
                        &white,
                        mean_scale,
                    );
                    constraint_rows[axis] = Some(row);
                }
            }
        }
        let mut gnss_rows = [None; 6];
        let mut gnss_local_h = Matrix::<6, 21>::zeros();
        if let (Some(gnss), Some(offset)) = (observations.gnss, gnss_offset) {
            let dense = prediction.dense(offset)?;
            let mut instantaneous =
                measurement::gnss(&dense.state, prediction.input, &self.config.geometry);
            let mut model = Prediction::transport_gnss(&dense, &instantaneous);
            gnss.velocity_projection.apply(&mut model);
            let projection = gnss.velocity_projection.matrix();
            let projected_velocity = if gnss.velocity_projection.dimensions() > 0 {
                projection * gnss.velocity_e.as_vector()
            } else {
                Vector::zeros()
            };
            for axis in 0..3 + gnss.velocity_projection.dimensions() {
                let residual = if axis < 3 {
                    (gnss.position_e[axis] - model.value[axis]) as f32
                } else {
                    projected_velocity[axis - 3] - model.value[axis] as f32
                };
                let kind = if axis < 3 {
                    MeasurementKind::GnssPosition
                } else {
                    MeasurementKind::GnssVelocity
                };
                gnss_rows[axis] = Some(append_row(
                    &mut joint, &model, axis, residual, kind, &prior, &white, mean_scale,
                ));
            }
            gnss.velocity_projection.apply(&mut instantaneous);
            gnss_local_h = instantaneous.h;
            let timing_derivative = &gnss_local_h * &dense.time_derivative;
            for (row, derivative) in timing_derivative.iter().enumerate() {
                gnss_local_h[(row, 18)] -= derivative;
            }
        }
        append_latent(
            &mut joint,
            prediction,
            &self.config,
            constraint_rows,
            gnss_rows,
            gnss_offset,
            &gnss_local_h,
        )?;
        let integral_scale = crate::float::sqrtf(prediction.dt);
        for (first, factor) in [
            (0, self.config.noise.rear_axle.factor()),
            (2, self.config.noise.gyro_turn.factor()),
        ] {
            if constraint_rows[first].is_some() {
                for axis in 0..2 {
                    if let Some(row) = constraint_rows[first + axis] {
                        for c in 0..2 {
                            joint.observation[row][joint.columns + c] =
                                factor[(axis, c)] * integral_scale;
                        }
                    }
                }
                joint.columns += 2;
            }
        }
        if let Some(gnss) = observations.gnss {
            let factor = gnss.covariance.factor();
            for axis in 0..6 {
                if let Some(row) = gnss_rows[axis] {
                    for c in 0..6 {
                        joint.observation[row][joint.columns + c] = factor[(axis, c)];
                    }
                }
            }
            joint.columns += 6;
        }
        let mut gates = self.config.gates.limits();
        if observations
            .gnss
            .is_some_and(|g| g.velocity_projection.dimensions() == 2)
        {
            gates[1] = self.config.gates.gnss_horizontal_velocity;
        }
        Ok(estimation::condition_navigation(
            &mut joint,
            gates.map(Some),
            &self.config.calibration.considered(),
        )?)
    }
}

#[allow(clippy::too_many_arguments)]
fn append_row<const M: usize, const C: usize, const R: usize>(
    joint: &mut JointFactor<C, R>,
    model: &Model<M>,
    axis: usize,
    residual: f32,
    kind: MeasurementKind,
    prior: &Matrix<21, 21>,
    white: &Matrix<6, 6>,
    scale: f32,
) -> usize {
    let row = joint.rows;
    joint.kinds[row] = kind;
    joint.residual[row] = residual;
    let h = model
        .h
        .block::<1, 21>(axis, 0)
        .expect("observation axis is in the model");
    let d = model
        .d
        .block::<1, 6>(axis, 0)
        .expect("observation axis is in the model");
    let destination = joint.observation.row_mut(row);
    prior.upper_triangular().premul_into(
        &h,
        &mut MapMut::<1, 21, _>::from_slice(&mut destination[..21]).expect("prior columns fit"),
    );
    white.upper_triangular().premul_into(
        &d,
        &mut MapMut::<1, 6, _>::from_slice(&mut destination[21..27]).expect("IMU columns fit"),
    );
    for value in &mut destination[21..27] {
        *value *= scale;
    }
    joint.rows += 1;
    row
}

/// Positive second-order frozen-system quadrature. Partitioning at the receiver
/// epoch preserves the clock/bias chronology and every shared latent column.
fn append_latent<const C: usize, const R: usize>(
    joint: &mut JointFactor<C, R>,
    prediction: &Prediction,
    config: &FilterConfig,
    constraint_rows: [Option<usize>; 4],
    gnss_rows: [Option<usize>; 6],
    gnss_offset: Option<f32>,
    gnss_h: &Matrix<6, 21>,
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
    let has_constraints = constraint_rows.iter().any(Option::is_some);
    let h = if has_constraints {
        measurement::constraints_selected(
            &midpoint,
            prediction.input,
            &config.geometry,
            constraint_rows[..2].iter().any(Option::is_some),
            constraint_rows[2..].iter().any(Option::is_some),
        )
        .h
    } else {
        Matrix::zeros()
    };
    // Preserve node-major factor columns but compute each source's sparse
    // response once. No three full 21-by-7 matrices are needed.
    let split = gnss_offset.unwrap_or(prediction.dt);
    let mut nodes = [(0.0, 0.0); 4];
    let mut node_count = 0;
    for (lo, hi) in [(0.0, split), (split, prediction.dt)] {
        if hi <= lo {
            continue;
        }
        let scale = crate::float::sqrtf((hi - lo) * 0.5);
        for node in [0.211_324_87_f32, 0.788_675_1_f32] {
            nodes[node_count] = (lo + node * (hi - lo), scale);
            node_count += 1;
        }
    }
    let force = midpoint
        .q_es
        .rotate(prediction.input.specific_force + midpoint.b_f);
    let first_column = joint.columns;
    for (source, &c) in sources[..source_count].iter().enumerate() {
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

        // B, A*B, A^2*B for this independent source column.
        let mut b = ErrorState::zeros();
        let mut ab = ErrorState::zeros();
        let mut aab = ErrorState::zeros();
        for row in 0..3 {
            b[9 + row] = intensity[(row, c)];
            b[12 + row] = intensity[(3 + row, c)];
            ab[3 + row] = acceleration[row];
            ab[6 + row] = angular_rate[row];
            aab[row] = acceleration[row];
            aab[3 + row] = -2.0 * coriolis[row] - attitude_acceleration[row];
            aab[6 + row] = -earth_rotation[row];
        }
        b[18] = intensity[(6, c)];

        for (node, &(impulse, scale)) in nodes[..node_count].iter().enumerate() {
            let remaining = prediction.dt - impulse;
            let column = first_column + node * source_count + source;
            for r in 0..21 {
                joint.error[(r, column)] =
                    scale * (b[r] + remaining * ab[r] + 0.5 * remaining * remaining * aab[r]);
            }
            if has_constraints {
                let integral = ErrorState::from_fn(|k, _| {
                    remaining * b[k] + 0.5 * remaining * remaining * ab[k]
                });
                for (axis, &selected) in constraint_rows.iter().enumerate() {
                    if let Some(row) = selected {
                        let observation = h.block::<1, 21>(axis, 0).expect("constraint row exists");
                        joint.observation[(row, column)] = scale * (observation * &integral)[0];
                    }
                }
            }
            if let Some(epoch) = gnss_offset
                && impulse <= epoch
            {
                let span = epoch - impulse;
                let at_epoch =
                    ErrorState::from_fn(|k, _| b[k] + span * ab[k] + 0.5 * span * span * aab[k]);
                for (axis, &selected) in gnss_rows.iter().enumerate() {
                    if let Some(row) = selected {
                        let observation =
                            gnss_h.block::<1, 21>(axis, 0).expect("receiver row exists");
                        joint.observation[(row, column)] = scale * (observation * &at_epoch)[0];
                    }
                }
            }
        }
    }
    joint.columns += node_count * source_count;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        for (rear_axle, gyro_turn) in [(false, false), (true, false), (false, true), (true, true)]
        {
            let observations = Observations {
                gnss: None,
                constraints: ConstraintValidity {
                    rear_axle,
                    gyro_turn,
                },
            };
            let small = filter
                .condition(&prediction, observations, None, 0.01)
                .unwrap();
            let full = filter
                .condition_with_capacity::<FACTOR_COLUMNS, { estimation::MAX_JOINT_ROWS }>(
                    &prediction,
                    observations,
                    None,
                    0.01,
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

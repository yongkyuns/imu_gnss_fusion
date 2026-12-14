//! One physical aperture, one common covariance factor, one correction.

use super::config::{ConfigError, FilterConfig, MeasurementCovariance};
use super::covariance::{NumericalError, Udu};
use super::estimation::{self, JointFactor, MeasurementKind, UpdateDiagnostics};
use super::math::{EARTH_RATE, Ecef, IDENTITY3, Ned, Rotation, add, cross, mat_vec};
use super::measurement::{self, Model};
use super::prediction::{ImuInput, Prediction};
use super::state::{ModelError, NominalState};

/// Maximum common factor: prior21 + IMU6 + four Gauss nodes*latent7 + receiver6
/// + constraint4. None of these temporary noise coordinates are filter states.
pub const FACTOR_COLUMNS: usize = 65;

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
    pub position_e: [f64; 3],
    pub velocity_e: [f32; 3],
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
    pub(crate) fn matrix(self) -> [[f32; 3]; 3] {
        match self {
            Self::Ecef => IDENTITY3,
            Self::HorizontalNed(q) => q.matrix(),
            Self::Unavailable => [[0.; 3]; 3],
        }
    }
    fn apply(self, model: &mut Model<6>) {
        let original = *model;
        let projection = self.matrix();
        for r in 0..3 {
            model.value[3 + r] = 0.;
            model.h[3 + r].fill(0.);
            model.d[3 + r].fill(0.);
            if r < self.dimensions() {
                model.value[3 + r] = (0..3)
                    .map(|k| projection[r][k] * original.value[3 + k] as f32)
                    .sum::<f32>() as f64;
                for c in 0..21 {
                    model.h[3 + r][c] = (0..3)
                        .map(|k| projection[r][k] * original.h[3 + k][c])
                        .sum();
                }
                for c in 0..6 {
                    model.d[3 + r][c] = (0..3)
                        .map(|k| projection[r][k] * original.d[3 + k][c])
                        .sum();
                }
            }
        }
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
    pub correction: [f32; 21],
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
        let prediction = Prediction::new(&self.state, interval.input, dt)?;
        let gnss_offset = if let Some(g) = observations.gnss {
            if !g.stamp_s.is_finite()
                || !g.position_e.iter().all(|x| x.is_finite())
                || (g.velocity_projection.dimensions() > 0
                    && !g.velocity_e.iter().all(|x| x.is_finite()))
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

        let mut correction =
            self.condition(&prediction, observations, gnss_offset, measured_aperture_s)?;
        let mut timing_rejected = false;
        if let Some(offset) = gnss_offset {
            let corrected_offset = offset - correction.delta[18];
            let receiver_accepted = correction.diagnostics.blocks[..2]
                .iter()
                .any(|b| b.accepted);
            if receiver_accepted && !(0.0..=dt).contains(&corrected_offset) {
                // Fixed-prior retry, not a second conditioning of the first posterior.
                correction = self.condition(
                    &prediction,
                    Observations {
                        gnss: None,
                        ..observations
                    },
                    None,
                    measured_aperture_s,
                )?;
                timing_rejected = true;
            }
        }
        let candidate = prediction.end.inject(&correction.delta)?;
        // Commit only after all state and factor calculations succeed.
        self.state = candidate;
        self.covariance = correction.covariance;
        self.epoch_s = interval.end_s;
        if let Some(g) = observations.gnss {
            self.last_gnss_stamp_s = Some(g.stamp_s);
        }
        Ok(StepReport {
            epoch_s: self.epoch_s,
            diagnostics: correction.diagnostics,
            timing_rejected,
            correction: correction.delta,
        })
    }

    fn condition(
        &self,
        prediction: &Prediction,
        observations: Observations,
        gnss_offset: Option<f32>,
        measured_aperture_s: f32,
    ) -> Result<estimation::Posterior, FilterError> {
        let mut joint = JointFactor::<FACTOR_COLUMNS>::zero();
        let prior = self.covariance.square_root();
        let white = self.config.noise.imu.factor();
        let mean_scale = 1.0 / crate::float::sqrtf(measured_aperture_s);
        for c in 0..21 {
            if prior[c][c] != 0.0 {
                for r in 0..21 {
                    joint.error[r][c] = upper_product(&prediction.transition[r], &prior, c);
                }
            }
        }
        for c in 0..6 {
            if white[c][c] != 0.0 {
                for r in 0..21 {
                    joint.error[r][21 + c] =
                        upper_product(&prediction.input_jacobian[r], &white, c) * mean_scale;
                }
            }
        }
        joint.columns = 27;
        let constraints =
            if observations.constraints.rear_axle || observations.constraints.gyro_turn {
                prediction.integrated_constraints(&self.config.geometry)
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
        let mut gnss_local_h = [[0.0; 21]; 6];
        if let (Some(gnss), Some(offset)) = (observations.gnss, gnss_offset) {
            let dense = prediction.dense(offset)?;
            let mut model = prediction.gnss_from_dense(&dense, &self.config.geometry);
            gnss.velocity_projection.apply(&mut model);
            let projection = gnss.velocity_projection.matrix();
            for axis in 0..3 + gnss.velocity_projection.dimensions() {
                let residual = if axis < 3 {
                    (gnss.position_e[axis] - model.value[axis]) as f32
                } else {
                    (0..3)
                        .map(|k| projection[axis - 3][k] * gnss.velocity_e[k])
                        .sum::<f32>()
                        - model.value[axis] as f32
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
            let mut instantaneous =
                measurement::gnss(&dense.state, prediction.input, &self.config.geometry);
            gnss.velocity_projection.apply(&mut instantaneous);
            gnss_local_h = instantaneous.h;
            for row in &mut gnss_local_h {
                row[18] -= row
                    .iter()
                    .zip(dense.time_derivative)
                    .map(|(a, b)| a * b)
                    .sum::<f32>();
            }
        }
        append_latent(
            &mut joint,
            prediction,
            &self.config,
            constraint_rows,
            gnss_rows,
            gnss_offset,
            gnss_local_h,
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
                                factor[axis][c] * integral_scale;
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
                        joint.observation[row][joint.columns + c] = factor[axis][c];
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

/// Product with a column of U sqrt(D); entries below its diagonal are zero.
fn upper_product<const N: usize>(a: &[f32; N], b: &[[f32; N]; N], column: usize) -> f32 {
    (0..=column).map(|k| a[k] * b[k][column]).sum()
}

#[allow(clippy::too_many_arguments)]
fn append_row<const M: usize>(
    joint: &mut JointFactor<FACTOR_COLUMNS>,
    model: &Model<M>,
    axis: usize,
    residual: f32,
    kind: MeasurementKind,
    prior: &[[f32; 21]; 21],
    white: &[[f32; 6]; 6],
    scale: f32,
) -> usize {
    let row = joint.rows;
    joint.kinds[row] = kind;
    joint.residual[row] = residual;
    for c in 0..21 {
        joint.observation[row][c] = upper_product(&model.h[axis], prior, c);
    }
    for c in 0..6 {
        joint.observation[row][21 + c] = upper_product(&model.d[axis], white, c) * scale;
    }
    joint.rows += 1;
    row
}

/// Positive second-order frozen-system quadrature. Partitioning at the receiver
/// epoch preserves the clock/bias chronology and every shared latent column.
fn append_latent(
    joint: &mut JointFactor<FACTOR_COLUMNS>,
    prediction: &Prediction,
    config: &FilterConfig,
    constraint_rows: [Option<usize>; 4],
    gnss_rows: [Option<usize>; 6],
    gnss_offset: Option<f32>,
    gnss_h: [[f32; 21]; 6],
) -> Result<(), FilterError> {
    let intensity = config.noise.bias_clock.factor();
    let mut sources = [0; 7];
    let mut source_count = 0;
    for column in 0..7 {
        if intensity[column][column] != 0.0 {
            sources[source_count] = column;
            source_count += 1;
        }
    }
    if source_count == 0 {
        return Ok(());
    }
    let midpoint = prediction.state_at(prediction.dt * 0.5)?;
    let h = if constraint_rows.iter().any(Option::is_some) {
        measurement::constraints(&midpoint, prediction.input, &config.geometry).h
    } else {
        [[0.0; 21]; 4]
    };
    let mut b = [[0.0; 7]; 21];
    b[9..15].copy_from_slice(&intensity[..6]);
    b[18] = intensity[6];
    // B has only correction/clock rows. A*B and A^2*B therefore use these
    // sparse blocks directly; the gravity-gradient block multiplies zero.
    let rotation = midpoint.q_es.matrix();
    let force = mat_vec(
        rotation,
        add(prediction.input.specific_force, midpoint.b_f.components),
    );
    let mut ab = [[0.0; 7]; 21];
    let mut aab = [[0.0; 7]; 21];
    for &c in &sources[..source_count] {
        let acceleration = mat_vec(
            rotation,
            [intensity[0][c], intensity[1][c], intensity[2][c]],
        );
        let angular_rate = mat_vec(
            rotation,
            [intensity[3][c], intensity[4][c], intensity[5][c]],
        );
        let coriolis = cross(EARTH_RATE, acceleration);
        let attitude_acceleration = cross(force, angular_rate);
        let earth_rotation = cross(EARTH_RATE, angular_rate);
        for r in 0..3 {
            ab[3 + r][c] = acceleration[r];
            ab[6 + r][c] = angular_rate[r];
            aab[r][c] = acceleration[r];
            aab[3 + r][c] = -2.0 * coriolis[r] - attitude_acceleration[r];
            aab[6 + r][c] = -earth_rotation[r];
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
                    joint.error[r][column] = scale
                        * (b[r][c]
                            + remaining * ab[r][c]
                            + 0.5 * remaining * remaining * aab[r][c]);
                }
                for axis in 0..4 {
                    if let Some(row) = constraint_rows[axis] {
                        joint.observation[row][column] = scale
                            * (0..21)
                                .map(|k| {
                                    h[axis][k]
                                        * (remaining * b[k][c]
                                            + 0.5 * remaining * remaining * ab[k][c])
                                })
                                .sum::<f32>();
                    }
                }
                if let Some(epoch) = gnss_offset
                    && impulse <= epoch
                {
                    let span = epoch - impulse;
                    for axis in 0..6 {
                        if let Some(row) = gnss_rows[axis] {
                            joint.observation[row][column] = scale
                                * (0..21)
                                    .map(|k| {
                                        gnss_h[axis][k]
                                            * (b[k][c]
                                                + span * ab[k][c]
                                                + 0.5 * span * span * aab[k][c])
                                    })
                                    .sum::<f32>();
                        }
                    }
                }
            }
            joint.columns += source_count;
        }
    }
    Ok(())
}

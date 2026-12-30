//! Joint state and observation updates over a sparse full covariance.
//!
//! The existing prediction and measurement models supply rows [J, L].
//! The leading columns multiply the prior error, whose covariance is P.
//! The remaining columns multiply common unit-variance process and sensor
//! noise. Each covariance entry is therefore J_i P J_j^T + L_i L_j^T.
use super::covariance::NumericalError;
use super::estimation::{
    BlockDiagnostic, ConditionError, MeasurementKind, ObservationBlock, UpdateDiagnostics,
};
use super::prediction::{POSITION_TRANSITION_COLUMNS, VELOCITY_TRANSITION_COLUMNS};
use super::state::{ERROR_DIM, ErrorIndex as E, ErrorState, IMU_INPUT_DIM};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use stack_algebra::Float as _;
use stack_algebra::robotics::left_jacobian;
use stack_algebra::{Factor, Matrix, Vector};

const N: usize = ERROR_DIM;
const OBS: usize = 10;
const JOINT: usize = N + OBS;

#[derive(Clone, Copy, Debug)]
/// Symmetric covariance of the 21-dimensional local error state.
pub struct DenseCovariance(pub(crate) Matrix<N, N>);

impl DenseCovariance {
    pub fn to_covariance(&self) -> Matrix<N, N> {
        self.0
    }

    pub fn variances(&self) -> Vector<N> {
        Vector::from_fn(|axis, _| self.0[(axis, axis)])
    }

    pub(crate) fn transform(&self, map: &Matrix<N, N>) -> Result<Matrix<N, N>, NumericalError> {
        let mut covariance = (map * self.0) * map.transpose();
        // Use one triangle for a symmetric result in finite precision.
        for column in 0..N {
            for row in column + 1..N {
                covariance[(column, row)] = covariance[(row, column)];
            }
        }
        validate_covariance(&covariance)?;
        Ok(covariance)
    }

    pub fn projected_variances<const M: usize>(
        &self,
        map: &Matrix<M, N>,
    ) -> Result<Vector<M>, NumericalError> {
        checked_variances(stack_algebra::covariance::projected_diagonal(&self.0, map))
    }

    pub(crate) fn car_attitude_variances(
        &self,
        sensor_error: &Matrix<3, 3>,
        mount_error: &Matrix<3, 3>,
    ) -> Result<Vector<3>, NumericalError> {
        // Keep the attitude-mount cross terms and the full state ordering.
        const AXES: [usize; 6] = [
            E::ATTITUDE,
            E::ATTITUDE + 1,
            E::ATTITUDE + 2,
            E::MOUNT,
            E::MOUNT + 1,
            E::MOUNT + 2,
        ];
        let covariance = Matrix::<6, 6>::from_fn(|i, j| self.0[(AXES[i], AXES[j])]);
        let mut map = Matrix::<3, 6>::zeros();
        map.block_mut_at::<3, 3, 0, 0>().copy_from(sensor_error);
        map.block_mut_at::<3, 3, 0, 3>().copy_from(mount_error);
        checked_variances(stack_algebra::covariance::projected_diagonal(
            &covariance,
            &map,
        ))
    }
}

fn checked_variances<const M: usize>(variance: Vector<M>) -> Result<Vector<M>, NumericalError> {
    for value in variance.iter() {
        if !value.is_finite() {
            return Err(NumericalError::NonFinite);
        }
        if *value < 0.0 {
            return Err(NumericalError::NegativeVariance);
        }
    }
    Ok(variance)
}

pub(crate) struct DenseEstimate {
    pub delta: ErrorState,
    pub covariance: DenseCovariance,
}

pub(crate) struct DenseCorrection {
    pub estimate: DenseEstimate,
    pub diagnostics: UpdateDiagnostics,
    #[cfg(feature = "schmidt-turn")]
    pub turn_axis_cross: Option<Matrix<N, 2>>,
}

/// Two independent considered OU axis errors. The ordinary navigation
/// and observation factors are unchanged. These fields supply the low-rank
/// contribution of the axis integral at a scheduled raw aperture.
#[cfg(feature = "schmidt-turn")]
#[derive(Clone, Copy)]
pub(crate) struct TurnAxisMoments {
    pub prior_cross: Matrix<N, 2>,
    pub forecast_cross: Matrix<N, 2>,
    pub decay: [f32; 2],
    pub coefficient: [f32; 2],
    pub measurement_variance: [f32; 2],
    pub measurement_end_cross: [f32; 2],
}

#[cfg(feature = "schmidt-turn")]
impl TurnAxisMoments {
    fn observation_cross(&self, row: &[f32]) -> [f32; 2] {
        let mut result = [0.; 2];
        for (i, &h) in row[..N].iter().enumerate() {
            if h != 0. {
                result[0] += h * self.prior_cross[(i, 0)];
                result[1] += h * self.prior_cross[(i, 1)];
            }
        }
        result
    }

    fn observation_covariance(&self, a: [f32; 2], b: [f32; 2], ai: usize, bi: usize) -> f32 {
        let mut value = 0.;
        if ai < 2 {
            value += self.coefficient[ai] * b[ai];
        }
        if bi < 2 {
            value += self.coefficient[bi] * a[bi];
        }
        if ai == bi && ai < 2 {
            value += self.measurement_variance[ai];
        }
        value
    }

    fn end_cross(&self) -> Matrix<N, 2> {
        Matrix::from_fn(|i, j| self.forecast_cross[(i, j)] * self.decay[j])
    }

    fn innovation_cross(&self, prior: [f32; 2], tag: usize) -> [f32; 2] {
        core::array::from_fn(|i| {
            self.decay[i] * prior[i]
                + if tag == i {
                    self.measurement_end_cross[i]
                } else {
                    0.
                }
        })
    }
}

pub(crate) struct DenseConditioner<'a, const C: usize> {
    pub error: Factor<N, C>,
    pub columns: usize,
    #[cfg(feature = "schmidt-turn")]
    pub turn_axis: Option<&'a TurnAxisMoments>,
    #[cfg(feature = "schmidt-turn")]
    turn_axis_tags: [usize; OBS],
    prior: &'a DenseCovariance,
    considered: [bool; N],
    diagnostics: UpdateDiagnostics,
    factors: Factor<OBS, C>,
    weighted: [[f32; N]; OBS],
    residual: [f32; OBS],
    rows: usize,
}

impl<'a, const C: usize> DenseConditioner<'a, C> {
    pub fn new(considered: [bool; N], prior: &'a DenseCovariance) -> Self {
        Self {
            error: Factor::zero(),
            columns: 0,
            #[cfg(feature = "schmidt-turn")]
            turn_axis: None,
            #[cfg(feature = "schmidt-turn")]
            turn_axis_tags: [2; OBS],
            prior,
            considered,
            diagnostics: UpdateDiagnostics::default(),
            factors: Factor::zero(),
            weighted: [[0.0; N]; OBS],
            residual: [0.0; OBS],
            rows: 0,
        }
    }

    pub fn update<const M: usize>(
        &mut self,
        block: &ObservationBlock<C, M>,
        kind: MeasurementKind,
        gate_limit: f32,
    ) -> Result<(), ConditionError> {
        if block.rows == 0 {
            return Ok(());
        }
        if !(gate_limit.is_finite() && gate_limit >= 0.0) {
            return Err(ConditionError::InvalidGate);
        }
        let mut weighted = [[0.0; N]; M];
        let mut lower = [[0.0f32; M]; M];
        let mut whitened = [0.0f32; M];
        let mut nis = 0.0;
        for i in 0..block.rows {
            let row = &block.factor[i][..self.columns];
            weighted[i] = self.weight(row);
            for j in 0..=i {
                let mut value = cross(&weighted[i], row, &block.factor[j][..self.columns]);
                #[cfg(feature = "schmidt-turn")]
                if let Some(axis) = self
                    .turn_axis
                    .as_ref()
                    .filter(|_| kind == MeasurementKind::GyroTurn)
                {
                    value += axis.observation_covariance(
                        axis.observation_cross(row),
                        axis.observation_cross(&block.factor[j][..self.columns]),
                        i,
                        j,
                    );
                }
                for k in 0..j {
                    value -= lower[i][k] * lower[j][k];
                }
                lower[i][j] = if i == j {
                    if !value.is_finite() {
                        return Err(NumericalError::NonFinite.into());
                    }
                    if value <= 0.0 {
                        return Err(NumericalError::Singular.into());
                    }
                    value.sqrt()
                } else {
                    value / lower[j][j]
                };
            }
            let mut value = block.residual[i];
            for (coefficient, residual) in lower[i][..i].iter().zip(&whitened) {
                value -= coefficient * residual;
            }
            whitened[i] = value / lower[i][i];
            nis += whitened[i] * whitened[i];
        }
        if !nis.is_finite() {
            return Err(NumericalError::NonFinite.into());
        }
        let accepted = nis <= gate_limit;
        self.diagnostics.blocks[kind.index()] = BlockDiagnostic {
            present: true,
            accepted,
            dimension: block.rows as u8,
            normalized_innovation_squared: nis,
            #[cfg(feature = "diagnostic-innovations")]
            innovation: Some(super::estimation::InnovationDiagnostic {
                residual: core::array::from_fn(|i| {
                    if i < block.rows {
                        block.residual[i]
                    } else {
                        0.0
                    }
                }),
                lower: core::array::from_fn(|i| {
                    core::array::from_fn(|j| {
                        if i < block.rows && j <= i {
                            lower[i][j]
                        } else {
                            0.0
                        }
                    })
                }),
            }),
        };
        if accepted {
            self.diagnostics.accepted_rows += block.rows as u8;
            for i in (0..block.rows).rev() {
                self.factors[self.rows] = block.factor[i];
                self.weighted[self.rows] = weighted[i];
                self.residual[self.rows] = block.residual[i];
                #[cfg(feature = "schmidt-turn")]
                {
                    self.turn_axis_tags[self.rows] = if kind == MeasurementKind::GyroTurn {
                        i
                    } else {
                        2
                    };
                }
                self.rows += 1;
            }
        }
        Ok(())
    }

    fn weight(&self, row: &[f32]) -> [f32; N] {
        let mut out = [0.0; N];
        for (j, &coefficient) in row[..N].iter().enumerate() {
            if coefficient != 0.0 {
                for (value, prior) in out
                    .iter_mut()
                    .zip(self.prior.0.as_slice()[j * N..(j + 1) * N].iter())
                {
                    *value += coefficient * prior;
                }
            }
        }
        out
    }

    pub fn finish(&self, state_columns: usize) -> Result<DenseCorrection, NumericalError> {
        let view = Conditioning {
            error: FactorRows::from_factor(&self.error),
            factors: FactorRows::from_factor(&self.factors),
            columns: self.columns,
            #[cfg(feature = "schmidt-turn")]
            turn_axis: self.turn_axis,
            #[cfg(feature = "schmidt-turn")]
            turn_axis_tags: &self.turn_axis_tags,
            prior: self.prior,
            considered: &self.considered,
            diagnostics: &self.diagnostics,
            weighted: &self.weighted,
            residual: &self.residual,
            rows: self.rows,
        };
        view.finish(state_columns)
    }
}

/// A borrowed row-major factor. Its stride comes from the original fixed
/// storage; the estimator still reserves the smaller capacity for IMU-only work.
#[derive(Clone, Copy)]
struct FactorRows<'a> {
    values: &'a [f32],
    stride: usize,
}

impl<'a> FactorRows<'a> {
    fn from_factor<const R: usize, const C: usize>(factor: &'a Factor<R, C>) -> Self {
        Self {
            values: factor.rows().as_slice().as_flattened(),
            stride: C,
        }
    }

    #[inline]
    fn row(self, index: usize, columns: usize) -> &'a [f32] {
        debug_assert!(columns <= self.stride);
        let start = index * self.stride;
        &self.values[start..start + columns]
    }
}

struct Conditioning<'a> {
    error: FactorRows<'a>,
    factors: FactorRows<'a>,
    columns: usize,
    #[cfg(feature = "schmidt-turn")]
    turn_axis: Option<&'a TurnAxisMoments>,
    #[cfg(feature = "schmidt-turn")]
    turn_axis_tags: &'a [usize; OBS],
    prior: &'a DenseCovariance,
    considered: &'a [bool; N],
    diagnostics: &'a UpdateDiagnostics,
    weighted: &'a [[f32; N]; OBS],
    residual: &'a [f32; OBS],
    rows: usize,
}

impl Conditioning<'_> {
    // The cubic joint update and state covariance work is identical for
    // receiver and IMU-only epochs. Compile it once without widening storage.
    #[inline(never)]
    fn finish(&self, state_columns: usize) -> Result<DenseCorrection, NumericalError> {
        debug_assert!(state_columns <= self.columns);
        #[cfg(feature = "schmidt-turn")]
        let mut turn_axis_cross = self.turn_axis.map(TurnAxisMoments::end_cross);
        #[cfg(feature = "schmidt-turn")]
        let turn_axis_prior = self.turn_axis.map(|axis| {
            core::array::from_fn::<_, OBS, _>(|i| {
                if i < self.rows {
                    axis.observation_cross(self.factors.row(i, self.columns))
                } else {
                    [0.; 2]
                }
            })
        });
        #[cfg(feature = "schmidt-turn")]
        let mut turn_axis_innovation =
            self.turn_axis
                .zip(turn_axis_prior.as_ref())
                .map(|(axis, prior)| {
                    core::array::from_fn::<_, OBS, _>(|i| {
                        axis.innovation_cross(prior[i], self.turn_axis_tags[i])
                    })
                });
        // Prediction-only epochs have no joint observation covariance to build.
        if self.rows == 0 {
            let mut covariance = Matrix::zeros();
            state_covariance(&self.prior.0, self.error, state_columns, |i, j, value| {
                covariance[(i, j)] = value;
                covariance[(j, i)] = value;
            });
            return self.corrected(
                covariance,
                ErrorState::zeros(),
                #[cfg(feature = "schmidt-turn")]
                turn_axis_cross,
            );
        }
        // Lower triangle contains both state covariance and the joint likelihood.
        let mut joint = [[0.0; JOINT]; JOINT];
        state_covariance(&self.prior.0, self.error, state_columns, |i, j, value| {
            joint[i][j] = value;
        });
        for i in 0..self.rows {
            let row = self.factors.row(i, self.columns);
            let weighted = &self.weighted[i];
            for (j, value) in joint[N + i][..N].iter_mut().enumerate() {
                // Receiver and constraint noise enters only the observation
                // rows. It has no products with an end-state factor row.
                let start = state_noise_start(j).min(state_columns);
                let error = self.error.row(j, state_columns);
                *value = state_prior_cross(j, weighted, error)
                    + dot_noise(&row[start..state_columns], &error[start..state_columns]);
                #[cfg(feature = "schmidt-turn")]
                if let Some(axis) = self.turn_axis.filter(|_| self.turn_axis_tags[i] < 2) {
                    let tag = self.turn_axis_tags[i];
                    *value += axis.forecast_cross[(j, tag)] * axis.coefficient[tag];
                }
            }
            for (j, value) in joint[N + i][N..=N + i].iter_mut().enumerate() {
                *value = cross(weighted, row, self.factors.row(j, self.columns));
                #[cfg(feature = "schmidt-turn")]
                if let Some((axis, prior)) = self.turn_axis.zip(turn_axis_prior.as_ref()) {
                    *value += axis.observation_covariance(
                        prior[i],
                        prior[j],
                        self.turn_axis_tags[i],
                        self.turn_axis_tags[j],
                    );
                }
            }
        }

        let mut residual = *self.residual;
        let mut delta = ErrorState::zeros();
        for i in 0..self.rows {
            let axis = N + i;
            let variance = joint[axis][axis];
            if !variance.is_finite() {
                return Err(NumericalError::NonFinite);
            }
            if variance <= 0.0 {
                return Err(NumericalError::Singular);
            }
            let inverse = 1.0 / variance;
            let mut innovation = joint[axis];
            // Read the cross-covariances with later residuals from the stored
            // triangle before changing any of those rows.
            for (later, row) in joint[..N + self.rows].iter().enumerate().skip(axis + 1) {
                innovation[later] = row[axis];
            }
            for j in 0..N {
                let gain = innovation[j] * inverse;
                if !self.considered[j] {
                    delta[j] += gain * residual[i];
                    #[cfg(feature = "schmidt-turn")]
                    if let Some((cross, innovations)) =
                        turn_axis_cross.as_mut().zip(turn_axis_innovation.as_ref())
                    {
                        for k in 0..2 {
                            cross[(j, k)] -= gain * innovations[i][k];
                        }
                    }
                }
                // Joseph form with a zero gain on considered coordinates.
                // It simplifies to the same rank-one term whenever either
                // coordinate is estimated.
                for (k, value) in joint[j][..=j].iter_mut().enumerate() {
                    if !self.considered[j] || !self.considered[k] {
                        *value -= gain * innovation[k];
                    }
                }
            }
            for j in i + 1..self.rows {
                let axis_j = N + j;
                let gain = joint[axis_j][axis] * inverse;
                #[cfg(feature = "schmidt-turn")]
                if let Some(innovations) = &mut turn_axis_innovation {
                    for k in 0..2 {
                        innovations[j][k] -= gain * innovations[i][k];
                    }
                }
                residual[j] -= gain * residual[i];
                for (value, weight) in joint[axis_j][..N].iter_mut().zip(&innovation) {
                    *value -= gain * weight;
                }
                for (value, weight) in joint[axis_j][axis + 1..=axis_j]
                    .iter_mut()
                    .zip(&innovation[axis + 1..])
                {
                    *value -= gain * weight;
                }
            }
        }

        let mut covariance = Matrix::<N, N>::from_fn(|i, j| joint[i.max(j)][i.min(j)]);
        reset_covariance(&mut covariance, &delta);
        #[cfg(feature = "schmidt-turn")]
        if let Some(cross) = &mut turn_axis_cross {
            for base in [E::ATTITUDE, E::MOUNT] {
                let angle = Vector::from_array([delta[base], delta[base + 1], delta[base + 2]]);
                let reset = left_jacobian(&angle);
                for column in 0..2 {
                    let transformed = reset
                        * Vector::from_array([
                            cross[(base, column)],
                            cross[(base + 1, column)],
                            cross[(base + 2, column)],
                        ]);
                    for row in 0..3 {
                        cross[(base + row, column)] = transformed[row];
                    }
                }
            }
        }
        self.corrected(
            covariance,
            delta,
            #[cfg(feature = "schmidt-turn")]
            turn_axis_cross,
        )
    }

    fn corrected(
        &self,
        covariance: Matrix<N, N>,
        delta: ErrorState,
        #[cfg(feature = "schmidt-turn")] turn_axis_cross: Option<Matrix<N, 2>>,
    ) -> Result<DenseCorrection, NumericalError> {
        validate_covariance(&covariance)?;
        #[cfg(feature = "schmidt-turn")]
        if turn_axis_cross
            .as_ref()
            .is_some_and(|cross| !cross.iter().all(|v| v.is_finite()))
        {
            return Err(NumericalError::NonFinite);
        }
        if !delta.iter().all(|v| v.is_finite()) {
            return Err(NumericalError::NonFinite);
        }
        Ok(DenseCorrection {
            estimate: DenseEstimate {
                delta,
                covariance: DenseCovariance(covariance),
            },
            diagnostics: *self.diagnostics,
            #[cfg(feature = "schmidt-turn")]
            turn_axis_cross,
        })
    }
}

/// Propagate the state-only factor into caller-owned candidate storage.
pub(crate) fn write_forecast<const C: usize>(
    prior: &DenseCovariance,
    error: &Factor<N, C>,
    columns: usize,
    covariance: &mut DenseCovariance,
) -> Result<(), NumericalError> {
    state_covariance(
        &prior.0,
        FactorRows::from_factor(error),
        columns,
        |i, j, value| {
            covariance.0[(i, j)] = value;
            covariance.0[(j, i)] = value;
        },
    );
    validate_covariance(&covariance.0)
}

fn validate_covariance(covariance: &Matrix<N, N>) -> Result<(), NumericalError> {
    for i in 0..N {
        if covariance[(i, i)] < 0.0 {
            return Err(NumericalError::NegativeVariance);
        }
    }
    if !covariance.iter().all(|v| v.is_finite()) {
        return Err(NumericalError::NonFinite);
    }
    Ok(())
}

fn state_covariance(
    prior: &Matrix<N, N>,
    error: FactorRows<'_>,
    columns: usize,
    mut write: impl FnMut(usize, usize, f32),
) {
    for i in 0..N {
        let left = error.row(i, columns);
        let weighted = state_weight(prior, i, left);
        let left_start = state_noise_start(i);
        for j in 0..=i {
            let right = error.row(j, columns);
            let start = left_start.max(state_noise_start(j)).min(columns);
            let value =
                state_prior_cross(j, &weighted, right) + dot_noise(&left[start..], &right[start..]);
            write(i, j, value);
        }
    }
}

fn state_weight(prior: &Matrix<N, N>, axis: usize, row: &[f32]) -> [f32; N] {
    let mut out = [0.0; N];
    match axis {
        E::POSITION..=E::POSITION_LAST => {
            weight_block::<0, POSITION_TRANSITION_COLUMNS>(prior, row, &mut out)
        }
        E::VELOCITY..=E::VELOCITY_LAST => {
            weight_block::<0, VELOCITY_TRANSITION_COLUMNS>(prior, row, &mut out)
        }
        E::ATTITUDE..=E::ATTITUDE_LAST => {
            weight_block::<{ E::ATTITUDE }, 3>(prior, row, &mut out);
            weight_block::<{ E::GYRO_CORRECTION }, 3>(prior, row, &mut out);
        }
        // The last twelve transition rows are exactly identity.
        _ => out.copy_from_slice(&prior.as_slice()[axis * N..(axis + 1) * N]),
    }
    out
}

// These are the nonzero blocks of DynamicJacobian::transition. Keep the
// accumulation in ascending source order, as in the dense control.
#[inline]
fn weight_block<const START: usize, const LEN: usize>(
    prior: &Matrix<N, N>,
    row: &[f32],
    out: &mut [f32; N],
) {
    for (offset, &coefficient) in row[START..START + LEN].iter().enumerate() {
        let base = (START + offset) * N;
        for (value, weight) in out.iter_mut().zip(&prior.as_slice()[base..base + N]) {
            *value += coefficient * weight;
        }
    }
}

#[inline]
fn state_prior_cross(axis: usize, weighted: &[f32; N], right: &[f32]) -> f32 {
    let mut prior = 0.0;
    match axis {
        E::POSITION..=E::POSITION_LAST => {
            dot_block::<0, POSITION_TRANSITION_COLUMNS>(weighted, right, &mut prior)
        }
        E::VELOCITY..=E::VELOCITY_LAST => {
            dot_block::<0, VELOCITY_TRANSITION_COLUMNS>(weighted, right, &mut prior)
        }
        E::ATTITUDE..=E::ATTITUDE_LAST => {
            dot_block::<{ E::ATTITUDE }, 3>(weighted, right, &mut prior);
            dot_block::<{ E::GYRO_CORRECTION }, 3>(weighted, right, &mut prior);
        }
        _ => prior = weighted[axis],
    }
    prior
}

// IMU sample noise drives the dynamic rows. Bias and clock get latent
// process noise. Mount and fixed geometry have no driving noise.
#[inline]
fn state_noise_start(axis: usize) -> usize {
    match axis {
        E::POSITION..=E::ATTITUDE_LAST => N,
        E::ACCEL_CORRECTION..=E::GYRO_CORRECTION_LAST | E::DELAY => N + IMU_INPUT_DIM,
        _ => usize::MAX,
    }
}

#[inline]
fn dot_block<const START: usize, const LEN: usize>(
    weighted: &[f32; N],
    right: &[f32],
    sum: &mut f32,
) {
    for (&a, &b) in weighted[START..START + LEN]
        .iter()
        .zip(&right[START..START + LEN])
    {
        *sum += a * b;
    }
}

fn cross(weighted: &[f32; N], left: &[f32], right: &[f32]) -> f32 {
    let mut prior = 0.0;
    dot_block::<0, N>(weighted, right, &mut prior);
    prior + dot_noise(&left[N..], &right[N..])
}

#[inline]
fn dot_noise(left: &[f32], right: &[f32]) -> f32 {
    let mut noise = 0.0;
    for (&a, &b) in left.iter().zip(right) {
        noise += a * b;
    }
    noise
}

fn reset_covariance(covariance: &mut Matrix<N, N>, delta: &ErrorState) {
    for base in [E::ATTITUDE, E::MOUNT] {
        let rotation = Vector::from_array([delta[base], delta[base + 1], delta[base + 2]]);
        if rotation.iter().all(|&axis| axis == 0.0) {
            continue;
        }
        let reset = left_jacobian(&rotation);
        for column in 0..N {
            let original = Vector::from_fn(|axis, _| covariance[(base + axis, column)]);
            let transformed = reset * original;
            for (axis, &value) in transformed.iter().enumerate() {
                covariance[(base + axis, column)] = value;
            }
        }
        for row in 0..N {
            let original = Vector::from_fn(|axis, _| covariance[(row, base + axis)]);
            let transformed = reset * original;
            for (axis, &value) in transformed.iter().enumerate() {
                covariance[(row, base + axis)] = value;
            }
        }
    }
    for column in 0..N {
        for row in column + 1..N {
            covariance[(column, row)] = covariance[(row, column)];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "schmidt-turn")]
    #[test]
    fn compact_turn_matches_explicit_considered_joint_covariance() {
        // Two navigation positions and two considered stationary OU axes.
        // Construct the explicit joint covariance of endpoint and observations
        // independently, with a correlated rear observation and two turn rows.
        let prior = DenseCovariance(Matrix::from_diagonal([1.; N]));
        let start_cross = Matrix::<N, 2>::from_fn(|i, j| match (i, j) {
            (0, 0) => 0.10,
            (1, 0) => 0.05,
            (0, 1) => -0.08,
            (1, 1) => 0.10,
            _ => 0.,
        });
        let axis = TurnAxisMoments {
            prior_cross: start_cross,
            forecast_cross: start_cross,
            decay: [0.8, 0.9],
            coefficient: [-0.2, 0.3],
            measurement_variance: [0.04, 0.05],
            measurement_end_cross: [-0.06, 0.07],
        };
        let mut update = DenseConditioner::<24>::new([false; N], &prior);
        update.turn_axis = Some(&axis);
        update.columns = 24;
        for i in 0..N {
            update.error[(i, i)] = 1.;
        }
        let mut rear = ObservationBlock::<24, 1>::zero(1);
        rear.factor[(0, 0)] = 1.;
        rear.factor[(0, 1)] = 0.4;
        rear.factor[(0, 21)] = 0.5;
        rear.residual[0] = 0.12;
        update
            .update(&rear, MeasurementKind::RearAxleVelocity, 100.)
            .unwrap();
        let mut turn = ObservationBlock::<24, 2>::zero(2);
        turn.factor[(0, 0)] = 0.6;
        turn.factor[(0, 22)] = 0.4;
        turn.factor[(1, 1)] = 0.7;
        turn.factor[(1, 23)] = 0.5;
        turn.residual = Vector::from_array([-0.18, 0.23]);
        update
            .update(&turn, MeasurementKind::GyroTurn, 100.)
            .unwrap();
        let estimate = update.finish(N).unwrap();

        // Explicit state and observation covariance, in order x0, x1,
        // b0_end, b1_end, rear, turn X, turn Y. Sequential conditioning
        // estimates only x0/x1; b remains considered with unchanged variance.
        let mut joint = [[0.0_f64; 7]; 7];
        let mut set = |i: usize, j: usize, value: f64| {
            joint[i][j] = value;
            joint[j][i] = value;
        };
        set(0, 0, 1.);
        set(1, 1, 1.);
        set(2, 2, 0.25);
        set(3, 3, 0.16);
        set(0, 2, 0.08);
        set(1, 2, 0.04);
        set(0, 3, -0.072);
        set(1, 3, 0.09);
        set(0, 4, 1.);
        set(1, 4, 0.4);
        set(2, 4, 0.096);
        set(3, 4, -0.036);
        set(0, 5, 0.58);
        set(1, 5, -0.01);
        set(2, 5, -0.012);
        set(3, 5, -0.0432);
        set(0, 6, -0.024);
        set(1, 6, 0.73);
        set(2, 6, 0.028);
        set(3, 6, 0.133);
        set(4, 4, 1.41);
        set(4, 5, 0.576);
        set(4, 6, 0.268);
        set(5, 5, 0.536);
        set(5, 6, -0.0214);
        set(6, 6, 0.832);
        let mut residual = [0.12_f64, -0.18, 0.23];
        let mut delta = [0.0_f64; 2];
        for i in 4..7 {
            let column = core::array::from_fn::<_, 7, _>(|j| joint[j][i]);
            for j in 0..2 {
                delta[j] += column[j] / column[i] * residual[i - 4];
            }
            for j in i + 1..7 {
                residual[j - 4] -= column[j] / column[i] * residual[i - 4];
            }
            for j in 0..7 {
                for k in 0..7 {
                    if (j < 2 || k < 2) || j > i || k > i {
                        joint[j][k] -= column[j] * column[k] / column[i];
                    }
                }
            }
        }
        for i in 0..2 {
            assert!((f64::from(estimate.estimate.delta[i]) - delta[i]).abs() < 1e-6);
            for j in 0..2 {
                assert!(
                    (f64::from(estimate.estimate.covariance.0[(i, j)]) - joint[i][j]).abs() < 1e-6
                );
                assert!(
                    (f64::from(estimate.turn_axis_cross.unwrap()[(i, j)]) - joint[i][j + 2]).abs()
                        < 1e-6
                );
            }
        }
    }

    #[cfg(feature = "diagnostic-innovations")]
    #[test]
    fn rejected_block_retains_original_residual_and_correlated_innovation() {
        let prior = DenseCovariance(Matrix::eye());
        let mut update = DenseConditioner::<23>::new([false; N], &prior);
        update.columns = 23;
        for i in 0..N {
            update.error[(i, i)] = 1.0;
        }
        let mut block = ObservationBlock::<23, 2>::zero(2);
        block.factor[(0, 0)] = 1.0;
        block.factor[(1, 1)] = 1.0;
        block.factor[(0, 21)] = 0.5;
        block.factor[(1, 21)] = 0.3;
        block.factor[(1, 22)] = 0.4;
        block.residual = Vector::from_array([100.0, 5.0]);
        update
            .update(&block, MeasurementKind::GnssVelocity, 1.0)
            .unwrap();
        let result = update.finish(23).unwrap();
        let diagnostic = result.diagnostics.blocks[MeasurementKind::GnssVelocity.index()];
        assert!(diagnostic.present);
        assert!(!diagnostic.accepted);
        assert_eq!(diagnostic.dimension, 2);
        let innovation = diagnostic.innovation.unwrap();
        assert_eq!(innovation.residual, [100.0, 5.0, 0.0]);
        let expected = [[1.25_f64, 0.15, 0.0], [0.15, 1.25, 0.0], [0.0; 3]];
        for i in 0..3 {
            for j in 0..3 {
                let covariance = (0..3)
                    .map(|k| f64::from(innovation.lower[i][k]) * f64::from(innovation.lower[j][k]))
                    .sum::<f64>();
                assert!((covariance - expected[i][j]).abs() < 2e-7);
            }
        }
        let z0 = f64::from(innovation.residual[0]) / f64::from(innovation.lower[0][0]);
        let z1 = (f64::from(innovation.residual[1]) - f64::from(innovation.lower[1][0]) * z0)
            / f64::from(innovation.lower[1][1]);
        assert!(
            (z0 * z0 + z1 * z1 - f64::from(diagnostic.normalized_innovation_squared)).abs() < 0.002
        );
        assert_eq!(
            result.estimate.covariance.to_covariance(),
            prior.to_covariance()
        );
        assert_eq!(result.estimate.delta, ErrorState::zeros());
    }

    #[test]
    fn car_attitude_projection_preserves_mount_correlations() {
        let covariance = DenseCovariance(Matrix::from_fn(|i, j| {
            0.001 * (i + j + 1) as f32 + if i == j { 2.0 } else { 0.0 }
        }));
        let sensor = Matrix::<3, 3>::from_fn(|i, j| (i + j + 1) as f32 * 0.1);
        let mount = Matrix::<3, 3>::from_fn(|i, j| -(i as f32 - j as f32 + 1.0) * 0.2);
        let mut full = Matrix::<3, N>::zeros();
        full.block_mut_at::<3, 3, 0, 6>().copy_from(&sensor);
        full.block_mut_at::<3, 3, 0, 15>().copy_from(&mount);
        assert_eq!(
            covariance.car_attitude_variances(&sensor, &mount),
            covariance.projected_variances(&full),
        );
    }

    #[test]
    fn sparse_prediction_matches_generic_joint_covariance() {
        let prior = DenseCovariance(Matrix::from_fn(|i, j| {
            0.001 * (i + j + 1) as f32 + if i == j { 2.0 } else { 0.0 }
        }));
        let mut update = DenseConditioner::<35>::new([false; N], &prior);
        update.columns = 35;
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[3..6].copy_from_slice(&[1., 4., 0.2]);
        values[6] = 1.;
        values[16] = 1.;
        let start = crate::navigation::state::NominalState::from_array(values).unwrap();
        let input = crate::navigation::prediction::ImuInput {
            specific_force: stack_algebra::robotics::Vector3::new(9.8, 0.1, -0.2),
            angular_rate: stack_algebra::robotics::Vector3::new(0.01, 0.02, 0.2),
        };
        let transition = crate::navigation::prediction::Prediction::new(&start, input, 0.01)
            .unwrap()
            .transition();
        for i in 0..N {
            for j in 0..update.columns {
                update.error[(i, j)] = if j < N {
                    transition[(i, j)]
                } else if j >= state_noise_start(i) {
                    ((i * 13 + j * 5) % 29) as f32 / 37.0 - 0.35
                } else {
                    0.0
                };
            }
        }
        state_covariance(
            &prior.0,
            FactorRows::from_factor(&update.error),
            update.columns,
            |i, j, value| {
                assert_eq!(
                    value,
                    cross(
                        &update.weight(&update.error[i]),
                        &update.error[i],
                        &update.error[j]
                    ),
                    "covariance at ({i}, {j})",
                );
            },
        );
    }
}

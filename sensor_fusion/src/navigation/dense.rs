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
#[cfg(test)]
use super::state::ErrorState;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use stack_algebra::Float as _;
use stack_algebra::robotics::left_jacobian;
use stack_algebra::{Factor, Matrix, Vector};

const N: usize = 21;
const OBS: usize = 10;
const JOINT: usize = N + OBS;

#[derive(Clone, Copy, Debug)]
/// Symmetric covariance of the 21-dimensional local error state.
pub struct DenseCovariance<const D: usize = N>(pub(crate) Matrix<D, D>);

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
        const AXES: [usize; 6] = [6, 7, 8, 15, 16, 17];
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

pub(crate) struct DenseEstimate<const D: usize = N> {
    pub delta: Vector<D>,
    pub covariance: DenseCovariance<D>,
}

pub(crate) struct DenseCorrection<const D: usize = N> {
    pub estimate: DenseEstimate<D>,
    pub diagnostics: UpdateDiagnostics,
}

pub(crate) struct DenseConditioner<'a, const C: usize, const D: usize = N, const J: usize = JOINT> {
    pub error: Factor<D, C>,
    pub columns: usize,
    prior: &'a DenseCovariance<D>,
    considered: [bool; D],
    diagnostics: UpdateDiagnostics,
    factors: Factor<OBS, C>,
    weighted: [[f32; D]; OBS],
    residual: [f32; OBS],
    rows: usize,
}

impl<'a, const C: usize, const D: usize, const J: usize> DenseConditioner<'a, C, D, J> {
    pub fn new(considered: [bool; D], prior: &'a DenseCovariance<D>) -> Self {
        Self {
            error: Factor::zero(),
            columns: 0,
            prior,
            considered,
            diagnostics: UpdateDiagnostics::default(),
            factors: Factor::zero(),
            weighted: [[0.0; D]; OBS],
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
        let mut weighted = [[0.0; D]; M];
        let mut lower = [[0.0f32; M]; M];
        let mut whitened = [0.0f32; M];
        let mut nis = 0.0;
        for i in 0..block.rows {
            let row = &block.factor[i][..self.columns];
            weighted[i] = self.weight(row);
            for j in 0..=i {
                let mut value = cross(&weighted[i], row, &block.factor[j][..self.columns]);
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
                self.rows += 1;
            }
        }
        Ok(())
    }

    fn weight(&self, row: &[f32]) -> [f32; D] {
        let mut out = [0.0; D];
        for (j, &coefficient) in row[..D].iter().enumerate() {
            if coefficient != 0.0 {
                for (value, prior) in out
                    .iter_mut()
                    .zip(self.prior.0.as_slice()[j * D..(j + 1) * D].iter())
                {
                    *value += coefficient * prior;
                }
            }
        }
        out
    }

    pub fn finish(&self, state_columns: usize) -> Result<DenseCorrection<D>, NumericalError> {
        let view = Conditioning::<D, J> {
            error: FactorRows::from_factor(&self.error),
            factors: FactorRows::from_factor(&self.factors),
            columns: self.columns,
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

struct Conditioning<'a, const D: usize, const J: usize> {
    error: FactorRows<'a>,
    factors: FactorRows<'a>,
    columns: usize,
    prior: &'a DenseCovariance<D>,
    considered: &'a [bool; D],
    diagnostics: &'a UpdateDiagnostics,
    weighted: &'a [[f32; D]; OBS],
    residual: &'a [f32; OBS],
    rows: usize,
}

impl<const D: usize, const J: usize> Conditioning<'_, D, J> {
    // The cubic joint update and state covariance work is identical for
    // receiver and IMU-only epochs. Compile it once without widening storage.
    #[inline(never)]
    fn finish(&self, state_columns: usize) -> Result<DenseCorrection<D>, NumericalError> {
        debug_assert!(state_columns <= self.columns);
        // Prediction-only epochs have no joint observation covariance to build.
        if self.rows == 0 {
            let mut covariance = Matrix::zeros();
            state_covariance(&self.prior.0, self.error, state_columns, |i, j, value| {
                covariance[(i, j)] = value;
                covariance[(j, i)] = value;
            });
            return self.corrected(covariance, Vector::<D>::zeros());
        }
        // Lower triangle contains both state covariance and the joint likelihood.
        let mut joint = [[0.0; J]; J];
        state_covariance(&self.prior.0, self.error, state_columns, |i, j, value| {
            joint[i][j] = value;
        });
        for i in 0..self.rows {
            let row = self.factors.row(i, self.columns);
            let weighted = &self.weighted[i];
            for (j, value) in joint[D + i][..D].iter_mut().enumerate() {
                // Receiver and constraint noise enters only the observation
                // rows. It has no products with an end-state factor row.
                let start = state_noise_start::<D>(j).min(state_columns);
                let error = self.error.row(j, state_columns);
                *value = state_prior_cross(j, weighted, error)
                    + dot_noise(&row[start..state_columns], &error[start..state_columns]);
            }
            for (j, value) in joint[D + i][D..=D + i].iter_mut().enumerate() {
                *value = cross(weighted, row, self.factors.row(j, self.columns));
            }
        }

        let mut residual = *self.residual;
        let mut delta = Vector::<D>::zeros();
        for i in 0..self.rows {
            let axis = D + i;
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
            for (later, row) in joint[..D + self.rows].iter().enumerate().skip(axis + 1) {
                innovation[later] = row[axis];
            }
            for j in 0..D {
                let gain = innovation[j] * inverse;
                if !self.considered[j] {
                    delta[j] += gain * residual[i];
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
                let axis_j = D + j;
                let gain = joint[axis_j][axis] * inverse;
                residual[j] -= gain * residual[i];
                for (value, weight) in joint[axis_j][..D].iter_mut().zip(&innovation) {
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

        let mut covariance = Matrix::<D, D>::from_fn(|i, j| joint[i.max(j)][i.min(j)]);
        reset_covariance(&mut covariance, &delta);
        self.corrected(covariance, delta)
    }

    fn corrected(
        &self,
        covariance: Matrix<D, D>,
        delta: Vector<D>,
    ) -> Result<DenseCorrection<D>, NumericalError> {
        validate_covariance(&covariance)?;
        if !delta.iter().all(|v| v.is_finite()) {
            return Err(NumericalError::NonFinite);
        }
        Ok(DenseCorrection {
            estimate: DenseEstimate {
                delta,
                covariance: DenseCovariance(covariance),
            },
            diagnostics: *self.diagnostics,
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

pub(super) fn validate_covariance<const D: usize>(
    covariance: &Matrix<D, D>,
) -> Result<(), NumericalError> {
    for i in 0..D {
        if covariance[(i, i)] < 0.0 {
            return Err(NumericalError::NegativeVariance);
        }
    }
    if !covariance.iter().all(|v| v.is_finite()) {
        return Err(NumericalError::NonFinite);
    }
    Ok(())
}

fn state_covariance<const D: usize>(
    prior: &Matrix<D, D>,
    error: FactorRows<'_>,
    columns: usize,
    mut write: impl FnMut(usize, usize, f32),
) {
    for i in 0..D {
        let left = error.row(i, columns);
        let weighted = state_weight(prior, i, left);
        let left_start = state_noise_start::<D>(i);
        for j in 0..=i {
            let right = error.row(j, columns);
            let start = left_start.max(state_noise_start::<D>(j)).min(columns);
            let value =
                state_prior_cross(j, &weighted, right) + dot_noise(&left[start..], &right[start..]);
            write(i, j, value);
        }
    }
}

fn state_weight<const D: usize>(prior: &Matrix<D, D>, axis: usize, row: &[f32]) -> [f32; D] {
    let mut out = [0.0; D];
    match axis {
        0..=2 => weight_block::<0, 12, D>(prior, row, &mut out),
        3..=5 => weight_block::<0, 15, D>(prior, row, &mut out),
        6..=8 => {
            weight_block::<6, 3, D>(prior, row, &mut out);
            weight_block::<12, 3, D>(prior, row, &mut out);
        }
        // The last twelve navigation transition rows are exactly identity.
        9..=20 => out.copy_from_slice(&prior.as_slice()[axis * D..(axis + 1) * D]),
        // Independent residual process states have diagonal decay.
        _ => {
            for (value, weight) in out
                .iter_mut()
                .zip(&prior.as_slice()[axis * D..(axis + 1) * D])
            {
                *value = row[axis] * weight;
            }
        }
    }
    out
}

// These are the nonzero blocks of DynamicJacobian::transition. Keep the
// accumulation in ascending source order, as in the dense control.
#[inline]
fn weight_block<const START: usize, const LEN: usize, const D: usize>(
    prior: &Matrix<D, D>,
    row: &[f32],
    out: &mut [f32; D],
) {
    for (offset, &coefficient) in row[START..START + LEN].iter().enumerate() {
        let base = (START + offset) * D;
        for (value, weight) in out.iter_mut().zip(&prior.as_slice()[base..base + D]) {
            *value += coefficient * weight;
        }
    }
}

#[inline]
fn state_prior_cross<const D: usize>(axis: usize, weighted: &[f32; D], right: &[f32]) -> f32 {
    let mut prior = 0.0;
    match axis {
        0..=2 => dot_block::<0, 12, D>(weighted, right, &mut prior),
        3..=5 => dot_block::<0, 15, D>(weighted, right, &mut prior),
        6..=8 => {
            dot_block::<6, 3, D>(weighted, right, &mut prior);
            dot_block::<12, 3, D>(weighted, right, &mut prior);
        }
        9..=20 => prior = weighted[axis],
        _ => prior = weighted[axis] * right[axis],
    }
    prior
}

// IMU sample noise drives the dynamic rows. Bias and clock get latent
// process noise. Mount and fixed geometry have no driving noise.
#[inline]
fn state_noise_start<const D: usize>(axis: usize) -> usize {
    match axis {
        0..=8 => D,
        9..=14 | 18 | 21..=22 => D + 6,
        _ => usize::MAX,
    }
}

#[inline]
fn dot_block<const START: usize, const LEN: usize, const D: usize>(
    weighted: &[f32; D],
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

fn cross<const D: usize>(weighted: &[f32; D], left: &[f32], right: &[f32]) -> f32 {
    let mut prior = 0.0;
    dot_block::<0, D, D>(weighted, right, &mut prior);
    prior + dot_noise(&left[D..], &right[D..])
}

#[inline]
fn dot_noise(left: &[f32], right: &[f32]) -> f32 {
    let mut noise = 0.0;
    for (&a, &b) in left.iter().zip(right) {
        noise += a * b;
    }
    noise
}

fn reset_covariance<const D: usize>(covariance: &mut Matrix<D, D>, delta: &Vector<D>) {
    for base in [6, 15] {
        let rotation = Vector::from_array([delta[base], delta[base + 1], delta[base + 2]]);
        if rotation.iter().all(|&axis| axis == 0.0) {
            continue;
        }
        let reset = left_jacobian(&rotation);
        for column in 0..D {
            let original = Vector::from_fn(|axis, _| covariance[(base + axis, column)]);
            let transformed = reset * original;
            for (axis, &value) in transformed.iter().enumerate() {
                covariance[(base + axis, column)] = value;
            }
        }
        for row in 0..D {
            let original = Vector::from_fn(|axis, _| covariance[(row, base + axis)]);
            let transformed = reset * original;
            for (axis, &value) in transformed.iter().enumerate() {
                covariance[(row, base + axis)] = value;
            }
        }
    }
    for column in 0..D {
        for row in column + 1..D {
            covariance[(column, row)] = covariance[(row, column)];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                } else if j >= state_noise_start::<N>(i) {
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

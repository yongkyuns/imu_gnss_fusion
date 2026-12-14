//! Covariance in unit-upper/diagonal form, `P = U D Uᵀ`.
//!
//! The runtime factors rectangular noise maps directly. Reverse modified
//! Gram–Schmidt uses positive sums for the diagonal pivots; a second projection
//! pass reduces loss of orthogonality in single precision. No inverse,
//! covariance subtraction, diagonal loading, or eigenvalue clipping is used.

/// An invalid or unrepresentable covariance calculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumericalError {
    InvalidDimension,
    NonFinite,
    NegativeVariance,
    AsymmetricCovariance,
    Singular,
    UnrepresentableCovariance,
    InvalidGate,
}

/// A fixed-size positive-semidefinite covariance factor.
///
/// Zero diagonal pivots represent exact, deliberately fixed directions. They
/// are valid for propagation but cannot be inverted by [`Self::solve`].
#[derive(Clone, Copy, Debug)]
pub struct Udu<const N: usize> {
    upper: [[f32; N]; N],
    diagonal: [f32; N],
}

impl<const N: usize> Udu<N> {
    /// An exact zero covariance, used to initialize caller-owned factor output.
    pub(crate) const fn zero() -> Self {
        let mut result = Self {
            upper: [[0.0; N]; N],
            diagonal: [0.0; N],
        };
        let mut i = 0;
        while i < N {
            result.upper[i][i] = 1.0;
            i += 1;
        }
        result
    }

    /// Constructs a covariance from independent coordinate variances.
    pub fn from_diagonal(diagonal: [f32; N]) -> Result<Self, NumericalError> {
        let mut upper = [[0.0; N]; N];
        for i in 0..N {
            finite(diagonal[i])?;
            if diagonal[i] < 0.0 {
                return Err(NumericalError::NegativeVariance);
            }
            upper[i][i] = 1.0;
        }
        Ok(Self { upper, diagonal })
    }

    /// Factors a user-supplied symmetric covariance, typically an initial prior.
    ///
    /// The input must be exactly symmetric. The propagation/update path uses
    /// [`Self::from_factor_in_place`] instead, avoiding covariance subtraction.
    pub fn from_covariance(covariance: &[[f32; N]; N]) -> Result<Self, NumericalError> {
        for i in 0..N {
            for j in 0..N {
                finite(covariance[i][j])?;
                if covariance[i][j] != covariance[j][i] {
                    return Err(NumericalError::AsymmetricCovariance);
                }
            }
        }
        let mut result = Self::from_diagonal([0.0; N])?;
        for j in (0..N).rev() {
            let mut diagonal = covariance[j][j];
            for k in j + 1..N {
                diagonal -= result.upper[j][k] * result.diagonal[k] * result.upper[j][k];
            }
            finite(diagonal)?;
            if diagonal < 0.0 {
                return Err(NumericalError::NegativeVariance);
            }
            result.diagonal[j] = diagonal;
            for i in 0..j {
                let mut off_diagonal = covariance[i][j];
                for k in j + 1..N {
                    off_diagonal -= result.upper[i][k] * result.diagonal[k] * result.upper[j][k];
                }
                if diagonal == 0.0 {
                    if off_diagonal != 0.0 {
                        return Err(NumericalError::Singular);
                    }
                } else {
                    result.upper[i][j] = off_diagonal / diagonal;
                    finite(result.upper[i][j])?;
                }
            }
        }
        Ok(result)
    }

    /// Factors `rows * rowsᵀ`; the first `columns` columns are active.
    ///
    /// Overwrites the supplied scratch rows with orthogonal residuals, so a
    /// rectangular joint factor does not need another large stack copy.
    pub fn from_factor_in_place<const C: usize>(
        rows: &mut [[f32; C]; N],
        columns: usize,
    ) -> Result<Self, NumericalError> {
        let mut result = Self::zero();
        Self::factor_into(rows, columns, &mut result)?;
        Ok(result)
    }

    /// The same factorization with caller-owned output, avoiding a second
    /// matrix-sized Result temporary in the interval update's stack frame.
    /// Both output and scratch rows are temporary and may change on failure.
    pub(crate) fn factor_into<const C: usize>(
        rows: &mut [[f32; C]; N],
        columns: usize,
        result: &mut Self,
    ) -> Result<(), NumericalError> {
        Self::factor_leading_into(rows, columns, N, result)
    }

    /// Factors only the leading active rows of a padded rectangular workspace.
    /// Inactive output coordinates remain exact zero-variance directions.
    pub(crate) fn factor_leading_into<const C: usize>(
        rows: &mut [[f32; C]; N],
        columns: usize,
        active_rows: usize,
        result: &mut Self,
    ) -> Result<(), NumericalError> {
        if columns > C || active_rows > N {
            return Err(NumericalError::InvalidDimension);
        }
        for row in &rows[..active_rows] {
            for &value in &row[..columns] {
                finite(value)?;
            }
        }
        // An exactly zero latent column contributes no stochastic dimension.
        // Once every available source direction has been spanned, later rows
        // are algebraically dependent; any residual is projection roundoff,
        // not an additional covariance direction. This exact rank bound needs
        // no pivot tolerance and is especially useful for deterministic priors
        // driven by only a few physical noise sources.
        let mut source_count = 0;
        for column in 0..columns {
            if rows[..active_rows].iter().any(|row| row[column] != 0.0) {
                if column != source_count {
                    for row in &mut rows[..active_rows] {
                        row[source_count] = row[column];
                    }
                }
                source_count += 1;
            }
        }
        // Removing exact zero columns preserves rows*rows^T while avoiding
        // arithmetic for absent noise sources and padded observation columns.
        let columns = source_count;
        result.diagonal.fill(0.0);
        for i in 0..N {
            result.upper[i].fill(0.0);
            result.upper[i][i] = 1.0;
        }
        let mut rank = 0;
        for j in (0..active_rows).rev() {
            if rank == source_count {
                for row in &mut rows[..=j] {
                    row[..columns].fill(0.0);
                }
                break;
            }
            let diagonal = dot(&rows[j][..columns], &rows[j][..columns]);
            finite(diagonal)?;
            result.diagonal[j] = diagonal;
            if diagonal == 0.0 {
                if rows[j][..columns].iter().any(|&value| value != 0.0) {
                    return Err(NumericalError::UnrepresentableCovariance);
                }
                continue;
            }
            rank += 1;
            let inverse = 1.0 / diagonal;
            for i in 0..j {
                // Reorthogonalization is inexpensive at navigation dimensions
                // and preserves small noise directions beside larger priors.
                for _ in 0..2 {
                    let cross = dot(&rows[i][..columns], &rows[j][..columns]);
                    let projection = if inverse.is_finite() {
                        cross * inverse
                    } else {
                        // A representable tiny pivot can have an overflowing
                        // reciprocal even when the projection itself is finite.
                        cross / diagonal
                    };
                    finite(projection)?;
                    if projection == 0.0 {
                        continue;
                    }
                    result.upper[i][j] += projection;
                    for k in 0..columns {
                        rows[i][k] -= projection * rows[j][k];
                    }
                }
                finite(result.upper[i][j])?;
            }
        }
        Ok(())
    }

    /// Exposes the unit-upper factor for inspection or factor assembly.
    pub const fn upper(&self) -> &[[f32; N]; N] {
        &self.upper
    }

    /// Diagonal pivots of `D`, not the marginal state variances.
    pub const fn pivots(&self) -> &[f32; N] {
        &self.diagonal
    }

    /// Writes `U sqrt(D)` into a larger factor without a temporary matrix.
    pub fn write_square_root<const C: usize>(
        &self,
        destination: &mut [[f32; C]; N],
        first_column: usize,
    ) -> Result<(), NumericalError> {
        if first_column > C || N > C - first_column {
            return Err(NumericalError::InvalidDimension);
        }
        for j in 0..N {
            let scale = crate::float::sqrtf(self.diagonal[j]);
            for i in 0..N {
                destination[i][first_column + j] = self.upper[i][j] * scale;
            }
        }
        Ok(())
    }

    /// `U sqrt(D)`, for small callers that need a square factor.
    pub fn square_root(&self) -> [[f32; N]; N] {
        let mut result = [[0.0; N]; N];
        for j in 0..N {
            let scale = crate::float::sqrtf(self.diagonal[j]);
            for i in 0..=j {
                result[i][j] = self.upper[i][j] * scale;
            }
        }
        result
    }

    /// Marginal variances, computed without reconstructing a dense covariance.
    pub fn variances(&self) -> [f32; N] {
        let mut result = [0.0; N];
        for i in 0..N {
            for j in i..N {
                // Weight first: U can be large when D describes a small-unit
                // coordinate, even though the resulting marginal is finite.
                result[i] += self.upper[i][j] * self.diagonal[j] * self.upper[i][j];
            }
        }
        result
    }

    /// Marginal variances of `map * error`, retaining every cross-covariance.
    ///
    /// Projects one square-root column at a time, avoiding a dense covariance
    /// and a full factor transformation when only output uncertainties are needed.
    pub fn projected_variances<const M: usize>(
        &self,
        map: &[[f32; N]; M],
    ) -> Result<[f32; M], NumericalError> {
        for row in map {
            for &value in row {
                finite(value)?;
            }
        }
        let mut result = [0.0; M];
        for j in 0..N {
            let scale = crate::float::sqrtf(self.diagonal[j]);
            if scale == 0.0 {
                continue;
            }
            let column: [f32; N] = core::array::from_fn(|i| self.upper[i][j] * scale);
            for i in 0..M {
                let projected = dot(&map[i][..=j], &column[..=j]);
                result[i] += projected * projected;
            }
        }
        for &value in &result {
            finite(value)?;
        }
        Ok(result)
    }

    /// Reconstructs `P` for diagnostics and independent numerical comparisons.
    pub fn to_covariance(&self) -> [[f32; N]; N] {
        let mut result = [[0.0; N]; N];
        for i in 0..N {
            for j in i..N {
                let mut value = 0.0;
                for k in j..N {
                    value += self.upper[i][k] * self.diagonal[k] * self.upper[j][k];
                }
                result[i][j] = value;
                result[j][i] = value;
            }
        }
        result
    }

    /// Solves `P x = rhs` with two triangular solves and diagonal division.
    pub fn solve(&self, rhs: &[f32; N]) -> Result<[f32; N], NumericalError> {
        self.solve_leading(rhs, N)
    }

    /// Computes `rhsᵀ P⁻¹ rhs` as a positive weighted sum of whitened rows.
    pub(crate) fn mahalanobis_leading(
        &self,
        rhs: &[f32; N],
        size: usize,
    ) -> Result<f32, NumericalError> {
        if size > N {
            return Err(NumericalError::InvalidDimension);
        }
        let mut whitened = [0.0; N];
        for i in (0..size).rev() {
            finite(rhs[i])?;
            if self.diagonal[i] <= 0.0 {
                return Err(NumericalError::Singular);
            }
            let mut value = rhs[i];
            for j in i + 1..size {
                value -= self.upper[i][j] * whitened[j];
            }
            whitened[i] = value;
        }
        let mut sum = 0.0;
        for i in 0..size {
            sum += whitened[i] * whitened[i] / self.diagonal[i];
        }
        finite(sum)?;
        Ok(sum)
    }

    /// Solves the leading active block of a zero-padded factor.
    ///
    /// Used by measurement marginals with fewer than the maximum row count.
    pub(crate) fn solve_leading(
        &self,
        rhs: &[f32; N],
        size: usize,
    ) -> Result<[f32; N], NumericalError> {
        if size > N {
            return Err(NumericalError::InvalidDimension);
        }
        let mut result = [0.0; N];
        for i in (0..size).rev() {
            finite(rhs[i])?;
            if self.diagonal[i] <= 0.0 {
                return Err(NumericalError::Singular);
            }
            let mut value = rhs[i];
            for j in i + 1..size {
                value -= self.upper[i][j] * result[j];
            }
            result[i] = value;
        }
        for i in 0..size {
            result[i] /= self.diagonal[i];
            finite(result[i])?;
        }
        for i in 0..size {
            let mut value = result[i];
            for j in 0..i {
                value -= self.upper[j][i] * result[j];
            }
            finite(value)?;
            result[i] = value;
        }
        Ok(result)
    }

    /// Refactors `A P Aᵀ`, e.g. the full rotation-error reset.
    pub fn transform(&self, map: &[[f32; N]; N]) -> Result<Self, NumericalError> {
        let mut factor = [[0.0; N]; N];
        for i in 0..N {
            for &value in &map[i] {
                finite(value)?;
            }
            for j in 0..N {
                let mut value = 0.0;
                for k in 0..=j {
                    value += map[i][k] * self.upper[k][j];
                }
                factor[i][j] = value;
            }
        }
        for j in 0..N {
            let scale = crate::float::sqrtf(self.diagonal[j]);
            for row in &mut factor {
                row[j] *= scale;
            }
        }
        Self::from_factor_in_place(&mut factor, N)
    }
}

#[inline]
pub(crate) fn finite(value: f32) -> Result<(), NumericalError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(NumericalError::NonFinite)
    }
}

/// Compensated dot product; all arithmetic remains single precision.
#[inline]
pub(crate) fn dot(left: &[f32], right: &[f32]) -> f32 {
    let count = left.len().min(right.len());
    if count < 16 {
        return dot_serial(left, right);
    }
    // Independent compensated lanes remove one long dependency chain without
    // reassociating a lane's arithmetic or requiring SIMD/fast-math features.
    let mut sums = [0.0; 4];
    let mut corrections = [0.0; 4];
    let (left_chunks, left_remainder) = left[..count].as_chunks::<4>();
    let (right_chunks, right_remainder) = right[..count].as_chunks::<4>();
    for (a, b) in left_chunks.iter().zip(right_chunks) {
        for lane in 0..4 {
            let term = a[lane] * b[lane] - corrections[lane];
            let next = sums[lane] + term;
            corrections[lane] = (next - sums[lane]) - term;
            sums[lane] = next;
        }
    }
    let mut sum = 0.0;
    let mut compensation = 0.0;
    for lane in 0..4 {
        for value in [sums[lane], -corrections[lane]] {
            let term = value - compensation;
            let next = sum + term;
            compensation = (next - sum) - term;
            sum = next;
        }
    }
    for (&a, &b) in left_remainder.iter().zip(right_remainder) {
        let term = a * b - compensation;
        let next = sum + term;
        compensation = (next - sum) - term;
        sum = next;
    }
    if sum.is_finite() {
        sum
    } else {
        // A lane can overflow even when interleaved positive and negative
        // products have a finite serial sum. Preserve that supported case.
        dot_serial(left, right)
    }
}

#[inline]
fn dot_serial(left: &[f32], right: &[f32]) -> f32 {
    let mut sum = 0.0;
    let mut compensation = 0.0;
    for (&a, &b) in left.iter().zip(right) {
        let term = a * b - compensation;
        let next = sum + term;
        compensation = (next - sum) - term;
        sum = next;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compensated_lanes_retain_precision_and_finite_interleaved_extremes() {
        for size in [0, 1, 3, 15, 16, 17, 41, 65] {
            let scales = [
                9.094947e-13_f32,
                9.536743e-7,
                1.0,
                1048576.0,
                1099511627776.0,
            ];
            let left: [f32; 65] = core::array::from_fn(|i| scales[i % 5]);
            let right: [f32; 65] = core::array::from_fn(|i| {
                let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
                sign * (1.0 + (i % 7) as f32 * 9.536743e-7) / scales[i % 5]
            });
            let expected: f64 = (0..size)
                .map(|i| f64::from(left[i]) * f64::from(right[i]))
                .sum();
            let result = f64::from(dot(&left[..size], &right[..size]));
            assert!((result - expected).abs() <= 2.0e-7 * size as f64);
        }
        let interleaved: [f32; 64] = core::array::from_fn(|i| match i % 4 {
            0 => 1.0e38,
            1 => -1.0e38,
            2 => 1.0,
            _ => -1.0,
        });
        assert_eq!(dot(&interleaved, &[1.0; 64]), 0.0);
    }

    #[test]
    fn exhausted_latent_dimensions_leave_exactly_zero_remaining_pivots() {
        // A zero prior, propagated with three acceleration sources: position
        // and velocity share the same three interval-mean errors. The factor
        // has only three stochastic dimensions despite six nonzero state rows.
        let velocity = [
            [0.0031622777_f32, 1.153e-9, -4.521e-10],
            [-1.153e-9, 0.0031622777, 2.013e-10],
            [4.521e-10, -2.013e-10, 0.0031622777],
        ];
        let original: [[f32; 7]; 6] = core::array::from_fn(|row| {
            let scale = if row < 3 { 0.0025 } else { 1.0 };
            core::array::from_fn(|column| {
                if (2..5).contains(&column) {
                    scale * velocity[row % 3][column - 2]
                } else {
                    0.0
                }
            })
        });
        let mut scratch = original;
        let factor = Udu::from_factor_in_place(&mut scratch, 7).unwrap();
        assert_eq!(&factor.pivots()[..3], &[0.0; 3]);
        let covariance = factor.to_covariance();
        for row in 0..6 {
            for column in 0..6 {
                let expected: f64 = (0..7)
                    .map(|k| f64::from(original[row][k]) * f64::from(original[column][k]))
                    .sum();
                let scale = (0..7)
                    .map(|k| (f64::from(original[row][k]) * f64::from(original[column][k])).abs())
                    .sum::<f64>();
                assert!((f64::from(covariance[row][column]) - expected).abs() <= scale * 1e-6);
            }
        }
    }

    #[test]
    fn factors_and_solves_correlated_covariance() {
        let original = [
            [1.0, 0.2, 0.5, -0.3],
            [0.1, 2.0, -0.4, 0.0],
            [0.5, 0.3, 0.0, 3.0],
        ];
        let mut rows = original;
        let factor = Udu::from_factor_in_place(&mut rows, 4).unwrap();
        let p = factor.to_covariance();
        for i in 0..3 {
            for j in 0..3 {
                let expected: f64 = (0..4)
                    .map(|k| original[i][k] as f64 * original[j][k] as f64)
                    .sum();
                assert!((p[i][j] as f64 - expected).abs() < 2.0e-6);
            }
        }
        let rhs = [2.0, -3.0, 0.2];
        let solution = factor.solve(&rhs).unwrap();
        for i in 0..3 {
            assert!((dot(&p[i], &solution) - rhs[i]).abs() < 2.0e-6);
        }
        let reconstructed = Udu::from_covariance(&p).unwrap().to_covariance();
        for i in 0..3 {
            for j in 0..3 {
                assert!((reconstructed[i][j] - p[i][j]).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn retains_small_noise_direction_without_subtraction() {
        // Forming P in f32 loses the 1e-8 diagonal increment beside 1.
        let mut rows = [[1.0, 1.0e-4], [1.0, 0.0]];
        let factor = Udu::from_factor_in_place(&mut rows, 2).unwrap();
        assert!((factor.pivots()[0] - 1.0e-8).abs() < 2.0e-15);
        assert_eq!(factor.pivots()[1], 1.0);
        assert!(
            factor
                .solve(&[0.0, 1.0])
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn finite_marginals_do_not_overflow_large_unit_upper_entries() {
        // A small-unit coordinate can be perfectly correlated with a normal
        // one. U is large, while both D and every marginal are representable.
        let mut rows = [[1.0_f32, 0.0], [1.0e-20, 0.0]];
        let factor = Udu::from_factor_in_place(&mut rows, 2).unwrap();
        let covariance = factor.to_covariance();
        let variances = factor.variances();
        assert!(variances.iter().all(|value| value.is_finite()));
        assert_eq!(variances[0], covariance[0][0]);
        assert_eq!(variances[1], covariance[1][1]);
        assert!((variances[0] - 1.0).abs() < 2.0e-5);
        assert!(variances[1] > 0.0);

        // Dense input factorization must use the same safe product ordering.
        // The slight diagonal margin keeps this rounded matrix positive definite.
        let input = [[1.0001_f32, 1.0e-20], [1.0e-20, 1.0e-40]];
        let restored = Udu::from_covariance(&input).unwrap().to_covariance();
        assert!((restored[0][0] - input[0][0]).abs() < 2.0e-7);
        assert_eq!(restored[0][1], input[0][1]);
        assert_eq!(restored[1][1], input[1][1]);
    }

    #[test]
    fn semidefinite_directions_remain_exact() {
        let mut rows = [[2.0, 0.0], [0.0, 0.0]];
        let factor = Udu::from_factor_in_place(&mut rows, 2).unwrap();
        assert_eq!(factor.pivots(), &[4.0, 0.0]);
        assert_eq!(factor.solve(&[0.0; 2]), Err(NumericalError::Singular));
        assert_eq!(
            Udu::from_diagonal([-1.0, 1.0]).unwrap_err(),
            NumericalError::NegativeVariance
        );
        assert_eq!(
            Udu::from_diagonal([f32::NAN]).unwrap_err(),
            NumericalError::NonFinite
        );
    }

    #[test]
    fn full_transform_preserves_cross_blocks() {
        let initial =
            Udu::from_covariance(&[[4.0, 0.5, 0.2], [0.5, 3.0, -0.4], [0.2, -0.4, 2.0]]).unwrap();
        let map = [[1.0, 0.2, -0.1], [0.0, 1.0, 0.3], [0.0, 0.0, 1.0]];
        let transformed = initial.transform(&map).unwrap().to_covariance();
        let p = initial.to_covariance();
        for i in 0..3 {
            for j in 0..3 {
                let mut expected = 0.0_f64;
                for k in 0..3 {
                    for l in 0..3 {
                        expected += map[i][k] as f64 * p[k][l] as f64 * map[j][l] as f64;
                    }
                }
                assert!((transformed[i][j] as f64 - expected).abs() < 2.0e-6);
            }
        }
    }

    #[test]
    fn projected_variances_retain_cancellation_of_correlated_errors() {
        // Two uncertain coordinates share the same latent error. Their
        // difference has only the independent residual variance.
        let mut rows = [[10.0_f32, 0.002, 0.0], [10.0, 0.0, 0.003]];
        let prior = Udu::from_factor_in_place(&mut rows, 3).unwrap();
        let map = [[1.0, -1.0], [1.0, 1.0]];
        let variances = prior.projected_variances(&map).unwrap();
        assert!((variances[0] - 13.0e-6).abs() < 1.0e-10);
        assert!((f64::from(variances[1]) - 400.000013).abs() < 5.0e-5);
        assert_eq!(
            prior.projected_variances(&[[f32::NAN, 0.0]]),
            Err(NumericalError::NonFinite)
        );
    }
}

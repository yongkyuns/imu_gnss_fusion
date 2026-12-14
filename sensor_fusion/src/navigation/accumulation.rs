//! Positive factors for an accumulated vehicle-constraint observation.
//!
//! The prior factor is ordered as four pending integrals followed by the
//! twenty-one navigation errors. Noise introduced after that prior is kept
//! separately. Rigid mounting and installed lengths have no process noise, so
//! its factor needs only the four integrals and sixteen driven navigation rows.
use super::covariance::{Factor, NumericalError, Udu};
use stack_algebra::covariance::compensated_dot;
use stack_algebra::{Matrix, MatrixWrite, Vector};

pub(crate) const ACCUM_DIM: usize = 25;
pub(crate) const PROCESS_DIM: usize = 20;
pub(crate) const PROCESS_NAV_INDICES: [usize; 16] =
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 18];

#[derive(Clone, Debug)]
pub(crate) struct Accumulation {
    pub prior: Factor<ACCUM_DIM, ACCUM_DIM>,
    pub process: Udu<PROCESS_DIM>,
    pub integral: Vector<4>,
}

impl Accumulation {
    pub const fn zero() -> Self {
        Self {
            prior: Factor::zero(),
            process: Udu::zero(),
            integral: Vector::from_columns([[0.0; 4]]),
        }
    }

    pub fn new(navigation: &Udu<21>) -> Self {
        let mut result = Self::zero();
        result
            .prior
            .block_mut_at::<21, 21, 4, 4>()
            .copy_from(&navigation.square_root());
        result
    }

    /// Retains the transported prior and compresses only new driving noise.
    /// This scratch is separate from the joint conditioning workspace.
    #[inline(never)]
    pub fn accumulate<const C: usize>(
        &mut self,
        factor: &Factor<ACCUM_DIM, C>,
        columns: usize,
        integral: Vector<4>,
    ) -> Result<(), NumericalError> {
        const PROCESS_COLUMNS: usize = 44;
        if columns < ACCUM_DIM || columns > C || columns - ACCUM_DIM > PROCESS_COLUMNS {
            return Err(NumericalError::InvalidDimension);
        }
        if !integral.iter().all(|value| value.is_finite()) {
            return Err(NumericalError::NonFinite);
        }
        let mut noise = Factor::<PROCESS_DIM, PROCESS_COLUMNS>::zero();
        for row in 0..PROCESS_DIM {
            let source = if row < 4 {
                row
            } else {
                4 + PROCESS_NAV_INDICES[row - 4]
            };
            for column in 0..columns - ACCUM_DIM {
                noise[(row, column)] = factor[(source, ACCUM_DIM + column)];
            }
        }
        Udu::factor_into(&mut noise, columns - ACCUM_DIM, &mut self.process)?;
        // Process compression does not inspect the transported prior. Check
        // representable total variances as well as finite source amplitudes:
        // a finite amplitude can still overflow when squared. Include pending
        // integrals, whose uncertainty must also survive until conditioning.
        let mut variances = Vector::<ACCUM_DIM>::from_fn(|row, _| {
            let source = &factor.row(row)[..ACCUM_DIM];
            compensated_dot(source, source)
        });
        let process_variances = self.process.variances();
        for row in 0..4 {
            variances[row] += process_variances[row];
        }
        for (row, &navigation) in PROCESS_NAV_INDICES.iter().enumerate() {
            variances[4 + navigation] += process_variances[4 + row];
        }
        if !variances.iter().all(|value| value.is_finite()) {
            return Err(NumericalError::NonFinite);
        }
        self.prior
            .copy_from(&factor.block_at::<ACCUM_DIM, ACCUM_DIM, 0, 0>());
        self.integral = integral;
        Ok(())
    }

    /// A receiver update may condition the pending integrals without consuming
    /// them. Their updated mean and all cross-covariances remain in this prior.
    pub fn rebase(
        &mut self,
        covariance: &Udu<ACCUM_DIM>,
        integral: Vector<4>,
    ) -> Result<(), NumericalError> {
        if !integral.iter().all(|value| value.is_finite()) {
            return Err(NumericalError::NonFinite);
        }
        self.prior.copy_square_root_at::<0>(covariance);
        self.process = Udu::zero();
        self.integral = integral;
        Ok(())
    }

    pub fn covariance(&self) -> NavigationCovariance<'_> {
        NavigationCovariance {
            prior: &self.prior,
            process: &self.process,
        }
    }
}

/// Current navigation covariance, represented by independent positive factors.
///
/// Queries retain all calibration cross-covariances without recompressing the
/// covariance while an observation is being accumulated. The first four prior
/// columns and process columns affect only the pending integrals; navigation
/// therefore needs twenty-one prior columns and sixteen process columns.
#[derive(Clone, Copy, Debug)]
pub struct NavigationCovariance<'a> {
    prior: &'a Factor<ACCUM_DIM, ACCUM_DIM>,
    process: &'a Udu<PROCESS_DIM>,
}

impl NavigationCovariance<'_> {
    pub fn variances(&self) -> Vector<21> {
        let mut result = Vector::from_fn(|row, _| {
            let source = &self.prior.row(row + 4)[4..];
            compensated_dot(source, source)
        });
        let process = self.process.variances();
        for (row, &navigation) in PROCESS_NAV_INDICES.iter().enumerate() {
            result[navigation] += process[row + 4];
        }
        result
    }

    pub fn projected_variances<const M: usize>(
        &self,
        map: &Matrix<M, 21>,
    ) -> Result<Vector<M>, NumericalError> {
        if !map.iter().all(|value| value.is_finite()) {
            return Err(NumericalError::NonFinite);
        }
        let process_map = Matrix::<M, PROCESS_DIM>::from_fn(|row, column| {
            if column < 4 {
                0.0
            } else {
                map[(row, PROCESS_NAV_INDICES[column - 4])]
            }
        });
        let mut result = self.process.projected_variances(&process_map)?;
        let rows = map.to_rows();
        for column in 4..ACCUM_DIM {
            let source: [f32; 21] = core::array::from_fn(|row| self.prior[(row + 4, column)]);
            for row in 0..M {
                let projected = compensated_dot(&rows[row], &source);
                result[row] += projected * projected;
            }
        }
        if result.iter().all(|value| value.is_finite()) {
            Ok(result)
        } else {
            Err(NumericalError::NonFinite)
        }
    }

    /// A rectangular root of the current 21-coordinate navigation covariance.
    /// Its 37 independent columns preserve the split prior/process model.
    pub fn square_root(&self) -> Factor<21, 37> {
        let mut result = Factor::zero();
        result
            .block_mut_at::<21, 21, 0, 0>()
            .copy_from(&self.prior.block_at::<21, 21, 4, 4>());
        for column in 0..16 {
            let scale = crate::float::sqrtf(self.process.pivots()[column + 4]);
            for (row, &navigation) in PROCESS_NAV_INDICES[..=column].iter().enumerate() {
                result[(navigation, 21 + column)] =
                    self.process.upper()[(row + 4, column + 4)] * scale;
            }
        }
        result
    }

    /// Reconstructs the symmetric covariance for diagnostics and comparison.
    pub fn to_covariance(&self) -> Matrix<21, 21> {
        let root = self.square_root();
        let mut result = Matrix::zeros();
        for row in 0..21 {
            for column in row..21 {
                let value = compensated_dot(root.row(row), root.row(column));
                result[(row, column)] = value;
                result[(column, row)] = value;
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_covariance_matches_independent_double_precision_gram() {
        let mut prior_factor = Factor::<25, 31>::from_fn(|row, column| {
            if row == column {
                0.2 + 0.01 * row as f32
            } else if column > row {
                0.003 * ((row * 7 + column * 3) % 17) as f32
            } else {
                0.0
            }
        });
        let prior = Udu::from_full_factor_in_place(&mut prior_factor).unwrap();
        let mut process_factor = Factor::<20, 26>::from_fn(|row, column| {
            if row == column {
                0.01 + 0.001 * row as f32
            } else if column > row {
                0.0002 * ((row * 3 + column * 5) % 11) as f32
            } else {
                0.0
            }
        });
        let process = Udu::from_full_factor_in_place(&mut process_factor).unwrap();
        let mut accumulation = Accumulation::new(&Udu::zero());
        let integral = Vector::from_array([0.1, -0.2, 0.3, -0.4]);
        accumulation.rebase(&prior, integral).unwrap();
        accumulation.process = process;
        assert_eq!(accumulation.integral, integral);

        let a = prior.square_root();
        let b = process.square_root();
        let mut expected = [[0.0_f64; 21]; 21];
        for row in 0..21 {
            for column in 0..21 {
                expected[row][column] = (0..25)
                    .map(|source| {
                        f64::from(a[(row + 4, source)]) * f64::from(a[(column + 4, source)])
                    })
                    .sum();
            }
        }
        for (row, &nav_row) in PROCESS_NAV_INDICES.iter().enumerate() {
            for (column, &nav_column) in PROCESS_NAV_INDICES.iter().enumerate() {
                expected[nav_row][nav_column] += (0..20)
                    .map(|source| {
                        f64::from(b[(row + 4, source)]) * f64::from(b[(column + 4, source)])
                    })
                    .sum::<f64>();
            }
        }
        let view = accumulation.covariance();
        let covariance = view.to_covariance();
        let variance = view.variances();
        for row in 0..21 {
            assert!((f64::from(variance[row]) - expected[row][row]).abs() < 2e-7);
            for column in 0..21 {
                assert!(
                    (f64::from(covariance[(row, column)]) - expected[row][column]).abs() < 2e-7
                );
            }
        }
        let map = Matrix::<3, 21>::from_fn(|row, column| {
            0.03 * ((row * 7 + column * 3) % 13) as f32 - 0.2
        });
        let projected = view.projected_variances(&map).unwrap();
        for axis in 0..3 {
            let mut reference = 0.0_f64;
            for row in 0..21 {
                for column in 0..21 {
                    reference += f64::from(map[(axis, row)])
                        * expected[row][column]
                        * f64::from(map[(axis, column)]);
                }
            }
            assert!((f64::from(projected[axis]) - reference).abs() < 2e-7);
        }
    }

    #[test]
    fn a_new_window_preserves_the_supplied_navigation_covariance() {
        let prior = Udu::from_diagonal(Vector::from_fn(|row, _| 0.01 * (row + 1) as f32)).unwrap();
        let window = Accumulation::new(&prior);
        let actual = window.covariance().to_covariance();
        let expected = prior.to_covariance();
        for row in 0..21 {
            for column in 0..21 {
                assert!((actual[(row, column)] - expected[(row, column)]).abs() < 3e-8);
            }
        }
    }
}

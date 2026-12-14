//! A joint interval correction from the accepted physical observations.
//!
//! State and residual rows share latent columns. This retains the correlation
//! between prediction, GNSS lever velocity, rear-axle velocity and gyro-turn
//! whenever they use the same physical IMU sample. Physical blocks are gated
//! before joint conditioning. Every estimated state uses the resulting full
//! state-residual covariance, including indirect sensitivity through the prior.

use super::covariance::{Factor, NumericalError};
use super::state::{ERROR_DIM, ErrorState};
use stack_algebra::Vector;
#[cfg(test)]
use stack_algebra::covariance::ScalarInnovation;
use stack_algebra::covariance::{self, Conditioned};
use stack_algebra::robotics::left_jacobian;

/// Largest individual physical observation (GNSS position or velocity).
pub const MAX_BLOCK_ROWS: usize = 3;

/// Original physical observation block, independent of row ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MeasurementKind {
    GnssPosition = 0,
    GnssVelocity = 1,
    RearAxleVelocity = 2,
    GyroTurn = 3,
}

impl MeasurementKind {
    pub const ALL: [Self; 4] = [
        Self::GnssPosition,
        Self::GnssVelocity,
        Self::RearAxleVelocity,
        Self::GyroTurn,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Temporary common-noise factor for a single physical aperture.
///
/// `error` and `observation` multiply the same independent unit-variance latent
/// variables. All noise scaling belongs in those columns. Receiver and model
/// noise are additional columns with zero entries in `error`.
#[derive(Debug)]
pub struct JointFactor<const C: usize, const M: usize> {
    pub error: Factor<ERROR_DIM, C>,
    pub observation: Factor<M, C>,
    pub residual: Vector<M>,
    pub kinds: [MeasurementKind; M],
    pub rows: usize,
    pub columns: usize,
}

impl<const C: usize, const M: usize> JointFactor<C, M> {
    pub const fn zero() -> Self {
        Self {
            error: Factor::zero(),
            observation: Factor::zero(),
            residual: Vector::from_columns([[0.0; M]]),
            kinds: [MeasurementKind::GnssPosition; M],
            rows: 0,
            columns: 0,
        }
    }
}

impl<const C: usize, const M: usize> Default for JointFactor<C, M> {
    fn default() -> Self {
        Self::zero()
    }
}

/// Statistical editing result for one original physical block.
#[derive(Clone, Copy, Debug, Default)]
pub struct BlockDiagnostic {
    pub present: bool,
    pub accepted: bool,
    pub dimension: u8,
    pub normalized_innovation_squared: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UpdateDiagnostics {
    pub blocks: [BlockDiagnostic; 4],
    pub accepted_rows: u8,
}

impl UpdateDiagnostics {
    pub fn accepted_mask(&self) -> u8 {
        self.blocks.iter().enumerate().fold(0, |mask, (i, block)| {
            mask | if block.present && block.accepted {
                1 << i
            } else {
                0
            }
        })
    }

    pub fn rejected_mask(&self) -> u8 {
        self.blocks.iter().enumerate().fold(0, |mask, (i, block)| {
            mask | if block.present && !block.accepted {
                1 << i
            } else {
                0
            }
        })
    }
}

/// Correction before nominal-state injection and the rotation-error reset.
#[derive(Clone, Copy, Debug)]
pub struct Correction<const GAIN_COLUMNS: usize> {
    /// Numerical result written directly into its final storage.
    pub estimate: Conditioned<ERROR_DIM, GAIN_COLUMNS>,
    pub diagnostics: UpdateDiagnostics,
}

/// Invalid physical gate or numerical conditioning input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionError {
    Numerical(NumericalError),
    InvalidGate,
}
impl From<NumericalError> for ConditionError {
    fn from(error: NumericalError) -> Self {
        Self::Numerical(error)
    }
}

/// Conditions the predicted error on the accepted residual blocks.
///
/// `gate_limits` contains per-block chi-square thresholds supplied by the
/// profile; `None` disables statistical editing for that block. A considered
/// coordinate has zero mean correction and retains its prior marginal variance;
/// its cross-covariances follow the actual estimator. Every other coordinate can
/// update through its covariance with the observations, even when its direct
/// observation Jacobian is zero. Input errors leave persistent state untouched.
/// The temporary error and observation factors are consumed during conditioning.
pub fn condition<const C: usize, const M: usize>(
    joint: &mut JointFactor<C, M>,
    gate_limits: [Option<f32>; 4],
    considered: &[bool; ERROR_DIM],
) -> Result<Correction<M>, ConditionError> {
    condition_impl::<C, M, M, M>(joint, gate_limits, considered, false)
}

/// Runtime correction with the rotation reset folded into its final factor.
#[cfg(test)]
fn condition_navigation<const C: usize, const M: usize>(
    joint: &mut JointFactor<C, M>,
    gate_limits: [Option<f32>; 4],
    considered: &[bool; ERROR_DIM],
) -> Result<Correction<0>, ConditionError> {
    condition_impl::<C, M, 0, MAX_BLOCK_ROWS>(joint, gate_limits, considered, true)
}

fn condition_impl<
    const C: usize,
    const M: usize,
    const GAIN_COLUMNS: usize,
    const GATE_ROWS: usize,
>(
    joint: &mut JointFactor<C, M>,
    gate_limits: [Option<f32>; 4],
    considered: &[bool; ERROR_DIM],
    reset: bool,
) -> Result<Correction<GAIN_COLUMNS>, ConditionError> {
    if joint.rows > M || joint.columns > C {
        return Err(NumericalError::InvalidDimension.into());
    }
    for limit in gate_limits.iter().flatten() {
        if !limit.is_finite() || *limit < 0.0 {
            return Err(ConditionError::InvalidGate);
        }
    }
    let mut diagnostics = UpdateDiagnostics::default();
    let mut accepted = [false; M];
    for kind in MeasurementKind::ALL {
        let mut selection = [false; M];
        for row in 0..joint.rows {
            selection[row] = joint.kinds[row] == kind;
        }
        if !selection[..joint.rows].iter().any(|selected| *selected) {
            continue;
        }
        let marginal = covariance::marginal_bounded::<M, C, GATE_ROWS>(
            &joint.observation,
            joint.rows,
            joint.columns,
            &selection,
        )?;
        if marginal.is_empty() {
            continue;
        }
        let mut residual = Vector::zeros();
        for row in 0..marginal.len() {
            residual[row] = joint.residual[marginal.indices()[row]];
        }
        let nis = marginal.mahalanobis_squared(&residual)?;
        let accept = gate_limits[kind.index()].is_none_or(|limit| nis <= limit);
        diagnostics.blocks[kind.index()] = BlockDiagnostic {
            present: true,
            accepted: accept,
            dimension: marginal.len() as u8,
            normalized_innovation_squared: nis,
        };
        if accept {
            for row in 0..joint.rows {
                accepted[row] |= selection[row];
            }
            diagnostics.accepted_rows += marginal.len() as u8;
        }
    }

    condition_selected(joint, &accepted, considered, diagnostics, reset).map_err(Into::into)
}

/// Conditions an initialization likelihood without gates or considered coordinates.
/// No measurement kind is assigned to gravity or other initialization data.
/// The same common-factor algebra preserves all prior cross-covariances.
pub fn condition_unrestricted<const C: usize, const M: usize>(
    joint: &mut JointFactor<C, M>,
) -> Result<Correction<M>, NumericalError> {
    condition_initialization_with_gain(joint, &[false; ERROR_DIM])
}

/// Conditions one initialization likelihood while honoring explicitly considered
/// coordinates. Observation Jacobians and all prior cross-covariances remain.
pub(crate) fn condition_initialization<const C: usize, const M: usize>(
    joint: &mut JointFactor<C, M>,
    considered: &[bool; ERROR_DIM],
) -> Result<Correction<0>, NumericalError> {
    condition_initialization_with_gain(joint, considered)
}

fn condition_initialization_with_gain<const C: usize, const M: usize, const GAIN_COLUMNS: usize>(
    joint: &mut JointFactor<C, M>,
    considered: &[bool; ERROR_DIM],
) -> Result<Correction<GAIN_COLUMNS>, NumericalError> {
    if joint.rows > M || joint.columns > C {
        return Err(NumericalError::InvalidDimension);
    }
    let mut selected = [false; M];
    selected[..joint.rows].fill(true);
    condition_selected(
        joint,
        &selected,
        considered,
        UpdateDiagnostics {
            accepted_rows: joint.rows as u8,
            ..UpdateDiagnostics::default()
        },
        false,
    )
}

/// Numerical conditioning is shared; physical selection and diagnostics stay here.
fn condition_selected<const C: usize, const M: usize, const GAIN_COLUMNS: usize>(
    joint: &mut JointFactor<C, M>,
    accepted: &[bool; M],
    considered: &[bool; ERROR_DIM],
    diagnostics: UpdateDiagnostics,
    reset: bool,
) -> Result<Correction<GAIN_COLUMNS>, NumericalError> {
    let mut result = Correction {
        estimate: Conditioned::zero(),
        diagnostics,
    };
    covariance::condition_selected_in_place_into(
        &mut joint.error,
        &mut joint.observation,
        &joint.residual,
        joint.rows,
        joint.columns,
        accepted,
        considered,
        &mut result.estimate,
        |delta, factor, columns| {
            if reset {
                reset_factor(factor, columns, delta);
            }
            Ok(())
        },
    )?;
    Ok(result)
}

/// A physical observation block with rows in the common state and noise coordinates.
pub(crate) struct ObservationBlock<const C: usize, const M: usize> {
    pub factor: Factor<M, C>,
    pub residual: Vector<M>,
    pub rows: usize,
    #[cfg(test)]
    prepared: [Option<ScalarInnovation>; M],
}

impl<const C: usize, const M: usize> ObservationBlock<C, M> {
    pub fn zero(rows: usize) -> Self {
        const {
            assert!(M <= MAX_BLOCK_ROWS);
        }
        debug_assert!(rows <= M);
        Self {
            factor: Factor::zero(),
            residual: Vector::zeros(),
            rows,
            #[cfg(test)]
            prepared: [None; M],
        }
    }
}

/// Earlier scalar innovations are retained only to condition later correlated
/// measurements. They are not a jointly gated measurement or a dense gain.
#[cfg(test)]
pub(crate) trait InnovationHistory {
    fn project(&self, row: &mut [f32], residual: &mut f32) -> Result<(), NumericalError>;
}

#[cfg(test)]
impl InnovationHistory for () {
    #[inline]
    fn project(&self, _: &mut [f32], _: &mut f32) -> Result<(), NumericalError> {
        Ok(())
    }
}

#[cfg(test)]
impl<A: InnovationHistory, B: InnovationHistory> InnovationHistory for (&A, &B) {
    #[inline]
    fn project(&self, row: &mut [f32], residual: &mut f32) -> Result<(), NumericalError> {
        self.0.project(row, residual)?;
        self.1.project(row, residual)
    }
}

#[cfg(test)]
impl<const C: usize, const M: usize> InnovationHistory for ObservationBlock<C, M> {
    fn project(&self, row: &mut [f32], residual: &mut f32) -> Result<(), NumericalError> {
        for i in (0..self.rows).rev() {
            if let Some(innovation) = self.prepared[i] {
                innovation.orthogonalize(&self.factor[i][..row.len()], row, residual)?;
            }
        }
        Ok(())
    }
}

/// All observations use the same independent source columns for this aperture.
/// The error factor is updated in place and compressed only once at the end.
#[cfg(test)]
pub(crate) struct ScalarConditioner<const C: usize> {
    pub error: Factor<ERROR_DIM, C>,
    pub columns: usize,
    considered: [bool; ERROR_DIM],
    delta: ErrorState,
    diagnostics: UpdateDiagnostics,
    support: [bool; C],
}

#[cfg(test)]
impl<const C: usize> ScalarConditioner<C> {
    pub fn new(considered: [bool; ERROR_DIM]) -> Self {
        Self {
            error: Factor::zero(),
            columns: 0,
            considered,
            delta: ErrorState::zeros(),
            diagnostics: UpdateDiagnostics::default(),
            support: [false; C],
        }
    }

    pub fn update<const M: usize>(
        &mut self,
        block: &mut ObservationBlock<C, M>,
        kind: MeasurementKind,
        gate_limit: f32,
        history: &impl InnovationHistory,
    ) -> Result<(), ConditionError> {
        if block.rows == 0 {
            return Ok(());
        }
        if !gate_limit.is_finite() || gate_limit < 0.0 {
            return Err(ConditionError::InvalidGate);
        }
        let columns = self.columns;
        // Gate the complete physical observation in the original common-noise
        // coordinates, before applying earlier scalar innovations.
        let marginal = covariance::marginal(&block.factor, block.rows, columns, &[true; M])?;
        let nis = marginal.mahalanobis_squared(&block.residual)?;
        let accepted = nis <= gate_limit;
        self.diagnostics.blocks[kind.index()] = BlockDiagnostic {
            present: true,
            accepted,
            dimension: block.rows as u8,
            normalized_innovation_squared: nis,
        };
        if !accepted {
            return Ok(());
        }

        self.diagnostics.accepted_rows += block.rows as u8;
        for row in block.factor.rows().take(block.rows) {
            for (seen, &value) in self.support[..columns].iter_mut().zip(row) {
                *seen |= value != 0.0;
            }
        }
        if self.support[..columns].iter().filter(|&&seen| seen).count()
            < usize::from(self.diagnostics.accepted_rows)
        {
            return Err(NumericalError::Singular.into());
        }

        for i in (0..block.rows).rev() {
            let mut rows = block.factor.rows_mut();
            let row = &mut rows.nth(i).expect("active scalar row")[..columns];
            let residual = &mut block.residual[i];
            history.project(row, residual)?;
            for (j, previous_row) in rows.take(block.rows - i - 1).enumerate().rev() {
                if let Some(previous) = block.prepared[i + 1 + j] {
                    previous.orthogonalize(&previous_row[..columns], row, residual)?;
                }
            }
            let innovation = ScalarInnovation::prepare(row, *residual)?;
            innovation.condition(row, &mut self.error, &self.considered, &mut self.delta)?;
            block.prepared[i] = Some(innovation);
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<Correction<0>, NumericalError> {
        reset_factor(&mut self.error, self.columns, &self.delta);
        let mut estimate = Conditioned::zero();
        estimate.delta = self.delta;
        super::covariance::Udu::factor_into(
            &mut self.error,
            self.columns,
            &mut estimate.covariance,
        )?;
        Ok(Correction {
            estimate,
            diagnostics: self.diagnostics,
        })
    }
}

fn reset_factor<const C: usize>(
    factor: &mut Factor<ERROR_DIM, C>,
    columns: usize,
    correction: &ErrorState,
) {
    for base in [6, 15] {
        let angle =
            Vector::from_array([correction[base], correction[base + 1], correction[base + 2]]);
        if angle.as_slice().iter().all(|&value| value == 0.0) {
            continue;
        }
        let rotation = left_jacobian(&angle);
        for column in 0..columns {
            let original = Vector::from_array([
                factor[base][column],
                factor[base + 1][column],
                factor[base + 2][column],
            ]);
            let projected = rotation * original;
            for row in 0..3 {
                factor[base + row][column] = projected[row];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_condition_retains_full_capacity_for_one_measurement_kind() {
        let mut joint = JointFactor::<4, 4>::zero();
        joint.rows = 4;
        joint.columns = 4;
        for row in 0..4 {
            joint.error[row][row] = 2.0;
            joint.observation[row][row] = 1.0;
            joint.residual[row] = (row + 1) as f32;
            joint.kinds[row] = MeasurementKind::GnssPosition;
        }

        let result = condition(&mut joint, [None; 4], &[false; ERROR_DIM]).unwrap();
        assert_eq!(result.diagnostics.accepted_rows, 4);
        assert_eq!(result.diagnostics.blocks[0].dimension, 4);
        assert_eq!(
            result.estimate.delta.segment_at::<4, 0>().into_array(),
            [2.0, 4.0, 6.0, 8.0]
        );
        assert_eq!(
            result.estimate.covariance.to_covariance(),
            stack_algebra::Matrix::zeros()
        );
    }

    #[test]
    fn source_rank_bound_rejects_roundoff_innovations_across_physical_blocks() {
        for unrestricted in [false, true] {
            let mut joint = JointFactor::<8, 3>::zero();
            joint.rows = 3;
            joint.columns = 8;
            joint.error[0][0] = 1.0;
            joint.error[1][7] = 1.0;
            for (row, source) in [[0.26, 0.7], [-0.31, 0.6], [0.77, 0.41]]
                .into_iter()
                .enumerate()
            {
                joint.observation[row][0] = source[0];
                joint.observation[row][7] = source[1];
            }
            joint.residual.as_mut_slice()[..3].copy_from_slice(&[0.1, 0.2, 0.3]);
            joint.kinds[..3].copy_from_slice(&[
                MeasurementKind::GnssPosition,
                MeasurementKind::GnssVelocity,
                MeasurementKind::GyroTurn,
            ]);
            let result = if unrestricted {
                condition_unrestricted(&mut joint).map_err(ConditionError::from)
            } else {
                condition(&mut joint, [None; 4], &[false; ERROR_DIM])
            };
            assert!(matches!(
                result,
                Err(ConditionError::Numerical(NumericalError::Singular))
            ));
        }
    }

    #[test]
    fn reset_before_factorization_preserves_all_posterior_cross_covariances() {
        let original = condition(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        let reset = super::super::state::reset_jacobian(&original.estimate.delta);
        let prior = original.estimate.covariance.to_covariance();
        let actual = condition_navigation(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        assert_eq!(actual.estimate.delta, original.estimate.delta);
        let posterior = actual.estimate.covariance.to_covariance();
        for i in 0..ERROR_DIM {
            for j in 0..ERROR_DIM {
                let mut expected = 0.0_f64;
                for k in 0..ERROR_DIM {
                    for l in 0..ERROR_DIM {
                        expected += f64::from(reset[(i, k)])
                            * f64::from(prior[(k, l)])
                            * f64::from(reset[(j, l)]);
                    }
                }
                assert!((f64::from(posterior[(i, j)]) - expected).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn tiny_scalar_variance_keeps_finite_gain_when_its_reciprocal_overflows() {
        let expected = condition(
            &mut direct_tilt_observation(),
            [None; 4],
            &[false; ERROR_DIM],
        )
        .unwrap();
        let mut scaled = direct_tilt_observation();
        for value in &mut scaled.observation[0] {
            *value *= 1.0e-20;
        }
        scaled.residual[0] *= 1.0e-20;
        let actual = condition(&mut scaled, [None; 4], &[false; ERROR_DIM]).unwrap();
        for state in 0..ERROR_DIM {
            assert!(actual.estimate.gain[(state, 0)].is_finite());
            // The subnormal innovation variance has reduced relative precision.
            assert!((actual.estimate.delta[state] - expected.estimate.delta[state]).abs() < 3.0e-5);
            assert!(
                (actual.estimate.gain[(state, 0)] * 1.0e-20 - expected.estimate.gain[(state, 0)])
                    .abs()
                    < 3.0e-5
            );
        }
    }

    fn example() -> JointFactor<25, 3> {
        let mut result = JointFactor::zero();
        result.rows = 2;
        result.columns = 25;
        for i in 0..ERROR_DIM {
            result.error[i][i] = 0.2 + 0.03 * i as f32;
        }
        result.error[0][15] = 0.08;
        result.error[12][16] = -0.06;
        result.kinds[0] = MeasurementKind::GnssVelocity;
        result.kinds[1] = MeasurementKind::GyroTurn;
        for column in 0..result.columns {
            result.observation[0][column] = 0.9 * result.error[0][column]
                + 0.5 * result.error[15][column]
                - 0.1 * result.error[16][column];
            result.observation[1][column] =
                0.7 * result.error[15][column] + 0.4 * result.error[16][column];
        }
        result.observation[0][21] = 0.3;
        result.observation[1][21] = 0.1; // Common noise, not independent copies.
        result.observation[1][22] = 0.2;
        result.residual[0] = 0.15;
        result.residual[1] = -0.2;
        result
    }

    /// The only direct state sensitivity is H[15]=1. Other updates must come
    /// from the prior correlation; observation noise is independent in column 21.
    fn direct_tilt_observation() -> JointFactor<23, 1> {
        let mut result = JointFactor::zero();
        result.rows = 1;
        result.columns = 23;
        for i in 0..ERROR_DIM {
            result.error[i][i] = 0.25 + 0.01 * i as f32;
        }
        result.error[15][15] = 0.8;
        result.error[0][15] = 0.3;
        result.error[12][15] = -0.2;
        result.kinds[0] = MeasurementKind::GyroTurn;
        result.observation[0] = result.error[15];
        result.observation[0][21] = 0.2;
        result.residual[0] = 0.4;
        result
    }

    fn prior_covariance<const C: usize, const M: usize>(
        joint: &JointFactor<C, M>,
    ) -> [[f64; ERROR_DIM]; ERROR_DIM] {
        core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                (0..joint.columns)
                    .map(|k| f64::from(joint.error[i][k]) * f64::from(joint.error[j][k]))
                    .sum()
            })
        })
    }

    fn assert_matches_dense_two_row_conditioning(
        original: &JointFactor<25, 3>,
        result: &Correction<3>,
        considered: &[bool; ERROR_DIM],
    ) {
        let mut s = [[0.0_f64; 2]; 2];
        let mut cross = [[0.0_f64; 2]; ERROR_DIM];
        for i in 0..2 {
            for j in 0..2 {
                s[i][j] = (0..original.columns)
                    .map(|k| {
                        f64::from(original.observation[i][k])
                            * f64::from(original.observation[j][k])
                    })
                    .sum();
            }
            for j in 0..ERROR_DIM {
                cross[j][i] = (0..original.columns)
                    .map(|k| {
                        f64::from(original.error[j][k]) * f64::from(original.observation[i][k])
                    })
                    .sum();
            }
        }
        let determinant = s[0][0] * s[1][1] - s[0][1] * s[1][0];
        assert!(determinant > 0.0);
        let mut expected_gain = [[0.0_f64; 2]; ERROR_DIM];
        for i in 0..ERROR_DIM {
            if !considered[i] {
                expected_gain[i][0] = (cross[i][0] * s[1][1] - cross[i][1] * s[1][0]) / determinant;
                expected_gain[i][1] = (cross[i][1] * s[0][0] - cross[i][0] * s[0][1]) / determinant;
            }
            for j in 0..2 {
                assert!(
                    (f64::from(result.estimate.gain[(i, j)]) - expected_gain[i][j]).abs() < 1.0e-6
                );
            }
            let expected_delta = expected_gain[i][0] * f64::from(original.residual[0])
                + expected_gain[i][1] * f64::from(original.residual[1]);
            assert!((f64::from(result.estimate.delta[i]) - expected_delta).abs() < 1.0e-6);
        }
        let prior = prior_covariance(original);
        let posterior = result.estimate.covariance.to_covariance();
        for i in 0..ERROR_DIM {
            for j in 0..ERROR_DIM {
                let mut expected = prior[i][j];
                for a in 0..2 {
                    expected -=
                        expected_gain[i][a] * cross[j][a] + cross[i][a] * expected_gain[j][a];
                    for b in 0..2 {
                        expected += expected_gain[i][a] * s[a][b] * expected_gain[j][b];
                    }
                }
                assert!((f64::from(posterior[(i, j)]) - expected).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn direct_tilt_observation_updates_other_states_through_prior_covariance() {
        let original = direct_tilt_observation();
        let prior = prior_covariance(&original);
        let innovation_variance = prior[15][15] + f64::from(original.observation[0][21]).powi(2);
        let result = condition(
            &mut direct_tilt_observation(),
            [None; 4],
            &[false; ERROR_DIM],
        )
        .unwrap();
        let posterior = result.estimate.covariance.to_covariance();
        for state in [0, 12, 15] {
            let expected_gain = prior[state][15] / innovation_variance;
            let expected_delta = expected_gain * f64::from(original.residual[0]);
            let expected_variance =
                prior[state][state] - prior[state][15].powi(2) / innovation_variance;
            assert_ne!(result.estimate.delta[state], 0.0);
            assert!((f64::from(result.estimate.gain[(state, 0)]) - expected_gain).abs() < 3e-7);
            assert!((f64::from(result.estimate.delta[state]) - expected_delta).abs() < 3e-7);
            assert!((f64::from(posterior[(state, state)]) - expected_variance).abs() < 3e-7);
            assert!(f64::from(posterior[(state, state)]) < prior[state][state]);
        }
    }

    #[test]
    fn uncorrelated_state_with_zero_direct_sensitivity_remains_unchanged() {
        let original = direct_tilt_observation();
        let prior = prior_covariance(&original);
        let result = condition(
            &mut direct_tilt_observation(),
            [None; 4],
            &[false; ERROR_DIM],
        )
        .unwrap();
        let posterior = result.estimate.covariance.to_covariance();
        for state in 0..ERROR_DIM {
            if ![0, 12, 15].contains(&state) {
                for column in 0..result.estimate.gain.as_slice().len() / ERROR_DIM {
                    assert_eq!(result.estimate.gain[(state, column)], 0.0);
                }
                assert_eq!(result.estimate.delta[state], 0.0);
                assert!((f64::from(posterior[(state, state)]) - prior[state][state]).abs() < 2e-7);
            }
        }
    }

    #[test]
    fn simultaneous_ordinary_and_turn_observations_use_full_joint_conditioning() {
        let original = example();
        let result = condition(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        assert_ne!(result.estimate.gain[(0, 1)], 0.0);
        assert_ne!(result.estimate.gain[(15, 0)], 0.0);
        assert_matches_dense_two_row_conditioning(&original, &result, &[false; ERROR_DIM]);
    }

    #[test]
    fn measurement_labels_do_not_change_ungated_gains() {
        let mut relabeled = example();
        relabeled.kinds[..relabeled.rows].fill(MeasurementKind::GyroTurn);
        let a = condition(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        let b = condition(&mut relabeled, [None; 4], &[false; ERROR_DIM]).unwrap();
        assert_eq!(a.estimate.gain, b.estimate.gain);
        assert_eq!(a.estimate.delta, b.estimate.delta);
        assert_eq!(
            a.estimate.covariance.to_covariance(),
            b.estimate.covariance.to_covariance()
        );
    }

    #[test]
    fn physical_row_permutation_does_not_change_joint_conditioning() {
        let mut permuted = example();
        let first_row = permuted.observation[0];
        permuted.observation[0] = permuted.observation[1];
        permuted.observation[1] = first_row;
        permuted.residual.as_mut_slice().swap(0, 1);
        permuted.kinds.swap(0, 1);
        let a = condition(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        let b = condition(&mut permuted, [None; 4], &[false; ERROR_DIM]).unwrap();
        let pa = a.estimate.covariance.to_covariance();
        let pb = b.estimate.covariance.to_covariance();
        for i in 0..ERROR_DIM {
            assert!((a.estimate.delta[i] - b.estimate.delta[i]).abs() < 2.0e-6);
            for row in 0..2 {
                assert!((a.estimate.gain[(i, row)] - b.estimate.gain[(i, 1 - row)]).abs() < 2.0e-6);
            }
            for j in 0..ERROR_DIM {
                assert!((pa[(i, j)] - pb[(i, j)]).abs() < 2.0e-6);
            }
        }
        for kind in MeasurementKind::ALL {
            let a_block = a.diagnostics.blocks[kind.index()];
            let b_block = b.diagnostics.blocks[kind.index()];
            assert_eq!(a_block.accepted, b_block.accepted);
            assert_eq!(a_block.dimension, b_block.dimension);
            assert!(
                (a_block.normalized_innovation_squared - b_block.normalized_innovation_squared)
                    .abs()
                    < 2e-6
            );
        }
    }

    #[test]
    fn gates_remove_whole_physical_blocks_before_joint_conditioning() {
        let mut joint = example();
        joint.rows = 3;
        joint.kinds[2] = MeasurementKind::GnssVelocity;
        joint.observation[2][2] = 0.2;
        joint.observation[2][23] = 0.3;
        joint.residual[0] = 100.0;
        let result = condition(
            &mut joint,
            [None, Some(9.0), None, None],
            &[false; ERROR_DIM],
        )
        .unwrap();
        let rejected = result.diagnostics.blocks[MeasurementKind::GnssVelocity.index()];
        assert!(!rejected.accepted);
        assert_eq!(rejected.dimension, 2);
        assert!(result.diagnostics.blocks[MeasurementKind::GyroTurn.index()].accepted);
        assert_eq!(result.diagnostics.accepted_rows, 1);
        for row in 0..ERROR_DIM {
            assert_eq!(result.estimate.gain[(row, 0)], 0.0);
            assert_eq!(result.estimate.gain[(row, 2)], 0.0);
        }
        let mut turn_only = example();
        let first_row = turn_only.observation[0];
        turn_only.observation[0] = turn_only.observation[1];
        turn_only.observation[1] = first_row;
        turn_only.residual.as_mut_slice().swap(0, 1);
        turn_only.kinds.swap(0, 1);
        turn_only.rows = 1;
        let expected = condition(&mut turn_only, [None; 4], &[false; ERROR_DIM]).unwrap();
        assert_eq!(result.estimate.delta, expected.estimate.delta);
        assert_eq!(
            result.estimate.covariance.to_covariance(),
            expected.estimate.covariance.to_covariance()
        );
        assert_ne!(result.estimate.delta[0], 0.0);
    }

    #[test]
    fn considered_coordinates_preserve_mean_and_variance_with_consistent_cross_covariance() {
        let original = example();
        let prior = prior_covariance(&original);
        for state in [0, 15] {
            let mut considered = [false; ERROR_DIM];
            considered[state] = true;
            let result = condition(&mut example(), [None; 4], &considered).unwrap();
            for column in 0..result.estimate.gain.as_slice().len() / ERROR_DIM {
                assert_eq!(result.estimate.gain[(state, column)], 0.0);
            }
            assert_eq!(result.estimate.delta[state], 0.0);
            let posterior = result.estimate.covariance.to_covariance();
            assert!((f64::from(posterior[(state, state)]) - prior[state][state]).abs() < 2e-7);
            assert!((0..ERROR_DIM).any(|other| {
                (f64::from(posterior[(state, other)]) - prior[state][other]).abs() > 1e-6
            }));
            assert_matches_dense_two_row_conditioning(&original, &result, &considered);
        }
    }

    #[test]
    fn no_measurements_only_refactors_prediction() {
        let mut joint = example();
        joint.rows = 0;
        let prior = prior_covariance(&joint);
        let result = condition(&mut joint, [None; 4], &[false; ERROR_DIM]).unwrap();
        assert_eq!(result.estimate.delta.as_slice(), &[0.0; ERROR_DIM]);
        assert_eq!(result.diagnostics.accepted_rows, 0);
        let posterior = result.estimate.covariance.to_covariance();
        for i in 0..ERROR_DIM {
            for j in 0..ERROR_DIM {
                assert!((f64::from(posterior[(i, j)]) - prior[i][j]).abs() < 2e-7);
            }
        }
    }

    #[test]
    fn streamed_scalar_blocks_match_correlated_batch_reference() {
        const C: usize = 31;
        fn block<const M: usize>(
            joint: &JointFactor<C, 10>,
            first: usize,
        ) -> ObservationBlock<C, M> {
            let mut result = ObservationBlock::zero(M);
            for i in 0..M {
                result.factor[i] = joint.observation[first + i];
                result.residual[i] = joint.residual[first + i];
            }
            result
        }

        for reject_velocity in [false, true] {
            let mut joint = JointFactor::<C, 10>::zero();
            joint.rows = 10;
            joint.columns = C;
            for r in 0..ERROR_DIM {
                joint.error[r][r] = 0.2 + 0.01 * r as f32;
                joint.error[r][21] = 0.03 * (r + 1) as f32;
            }
            joint.kinds = [
                MeasurementKind::RearAxleVelocity,
                MeasurementKind::RearAxleVelocity,
                MeasurementKind::GyroTurn,
                MeasurementKind::GyroTurn,
                MeasurementKind::GnssPosition,
                MeasurementKind::GnssPosition,
                MeasurementKind::GnssPosition,
                MeasurementKind::GnssVelocity,
                MeasurementKind::GnssVelocity,
                MeasurementKind::GnssVelocity,
            ];
            for r in 0..10 {
                for c in 0..C {
                    joint.observation[r][c] =
                        joint.error[r][c] + 0.1 * joint.error[(r + 3) % ERROR_DIM][c];
                }
                joint.observation[r][21 + r] += 0.1;
                joint.residual[r] = 0.02 * (r + 1) as f32;
            }
            if reject_velocity {
                joint.residual[7] = 100.;
            }
            let mut considered = [false; ERROR_DIM];
            considered[15] = true;
            let gates = [100., 100., 100., 100.];
            let mut streamed = ScalarConditioner::<C>::new(considered);
            streamed.error = joint.error;
            streamed.columns = C;
            let mut velocity = block::<3>(&joint, 7);
            streamed
                .update(&mut velocity, MeasurementKind::GnssVelocity, gates[1], &())
                .unwrap();
            let mut position = block::<3>(&joint, 4);
            streamed
                .update(
                    &mut position,
                    MeasurementKind::GnssPosition,
                    gates[0],
                    &velocity,
                )
                .unwrap();
            let history = (&velocity, &position);
            let mut turn = block::<2>(&joint, 2);
            streamed
                .update(&mut turn, MeasurementKind::GyroTurn, gates[3], &history)
                .unwrap();
            let mut rear = block::<2>(&joint, 0);
            streamed
                .update(
                    &mut rear,
                    MeasurementKind::RearAxleVelocity,
                    gates[2],
                    &(&history, &turn),
                )
                .unwrap();
            let actual = streamed.finish().unwrap();
            let expected = condition_navigation(&mut joint, gates.map(Some), &considered).unwrap();
            assert_eq!(
                actual.diagnostics.accepted_mask(),
                expected.diagnostics.accepted_mask()
            );
            assert_eq!(
                actual.diagnostics.accepted_rows,
                expected.diagnostics.accepted_rows
            );
            assert_eq!(actual.estimate.delta, expected.estimate.delta);
            assert_eq!(
                actual.estimate.covariance.to_covariance(),
                expected.estimate.covariance.to_covariance()
            );
        }
    }

    #[test]
    fn initialization_and_ungated_update_share_the_same_joint_algebra() {
        let ordinary = condition(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        let initialization = condition_unrestricted(&mut example()).unwrap();
        assert_eq!(ordinary.estimate.gain, initialization.estimate.gain);
        assert_eq!(ordinary.estimate.delta, initialization.estimate.delta);
        assert_eq!(
            ordinary.estimate.covariance.to_covariance(),
            initialization.estimate.covariance.to_covariance()
        );
    }
}

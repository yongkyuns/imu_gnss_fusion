//! A joint interval correction from the accepted physical observations.
//!
//! State and residual rows share latent columns. This retains the correlation
//! between prediction, GNSS lever velocity, rear-axle velocity and gyro-turn
//! whenever they use the same physical IMU sample. Physical blocks are gated
//! before joint conditioning. Every estimated state uses the resulting full
//! state-residual covariance, including indirect sensitivity through the prior.

use super::covariance::{NumericalError, Udu, dot, finite};
use super::math::left_jacobian;
use super::state::{ERROR_DIM, ErrorState};

/// Three antenna position, three antenna velocity and four constraint rows.
pub const MAX_OBSERVATIONS: usize = 10;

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
pub struct JointFactor<const C: usize> {
    pub error: [[f32; C]; ERROR_DIM],
    pub observation: [[f32; C]; MAX_OBSERVATIONS],
    pub residual: [f32; MAX_OBSERVATIONS],
    pub kinds: [MeasurementKind; MAX_OBSERVATIONS],
    pub rows: usize,
    pub columns: usize,
}

impl<const C: usize> JointFactor<C> {
    pub const fn zero() -> Self {
        Self {
            error: [[0.0; C]; ERROR_DIM],
            observation: [[0.0; C]; MAX_OBSERVATIONS],
            residual: [0.0; MAX_OBSERVATIONS],
            kinds: [MeasurementKind::GnssPosition; MAX_OBSERVATIONS],
            rows: 0,
            columns: 0,
        }
    }
}

impl<const C: usize> Default for JointFactor<C> {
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
pub struct Correction {
    pub delta: ErrorState,
    pub covariance: Udu<ERROR_DIM>,
    /// Gain in the original row order; rejected columns and considered rows are zero.
    pub gain: [[f32; MAX_OBSERVATIONS]; ERROR_DIM],
    pub diagnostics: UpdateDiagnostics,
}

/// Runtime posterior; gain matrices are produced only by the inspection API.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Posterior {
    pub delta: ErrorState,
    pub covariance: Udu<ERROR_DIM>,
    pub diagnostics: UpdateDiagnostics,
}

impl Posterior {
    fn with_gain(self, gain: [[f32; MAX_OBSERVATIONS]; ERROR_DIM]) -> Correction {
        Correction {
            delta: self.delta,
            covariance: self.covariance,
            gain,
            diagnostics: self.diagnostics,
        }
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
pub fn condition<const C: usize>(
    joint: &mut JointFactor<C>,
    gate_limits: [Option<f32>; 4],
    considered: &[bool; ERROR_DIM],
) -> Result<Correction, NumericalError> {
    let mut gain = [[0.0; MAX_OBSERVATIONS]; ERROR_DIM];
    let result = condition_impl(joint, gate_limits, considered, false, &mut gain)?;
    Ok(result.with_gain(gain))
}

/// Navigation conditioning includes the rotation-chart reset in the rectangular
/// posterior factor, so state injection needs only one final factorization.
pub(crate) fn condition_navigation<const C: usize>(
    joint: &mut JointFactor<C>,
    gate_limits: [Option<f32>; 4],
    considered: &[bool; ERROR_DIM],
) -> Result<Posterior, NumericalError> {
    condition_impl(
        joint,
        gate_limits,
        considered,
        true,
        &mut [[0.0; 0]; ERROR_DIM],
    )
}

fn condition_impl<const C: usize, const GAIN_COLUMNS: usize>(
    joint: &mut JointFactor<C>,
    gate_limits: [Option<f32>; 4],
    considered: &[bool; ERROR_DIM],
    reset: bool,
    gain: &mut [[f32; GAIN_COLUMNS]; ERROR_DIM],
) -> Result<Posterior, NumericalError> {
    if joint.rows > MAX_OBSERVATIONS || joint.columns > C {
        return Err(NumericalError::InvalidDimension);
    }
    for limit in gate_limits.iter().flatten() {
        if !limit.is_finite() || *limit < 0.0 {
            return Err(NumericalError::InvalidGate);
        }
    }
    for row in &joint.error {
        for &value in &row[..joint.columns] {
            finite(value)?;
        }
    }
    for row in 0..joint.rows {
        finite(joint.residual[row])?;
        for &value in &joint.observation[row][..joint.columns] {
            finite(value)?;
        }
    }

    let mut diagnostics = UpdateDiagnostics::default();
    let mut accepted = [false; MAX_OBSERVATIONS];
    for kind in MeasurementKind::ALL {
        let mut selection = [false; MAX_OBSERVATIONS];
        for row in 0..joint.rows {
            selection[row] = joint.kinds[row] == kind;
        }
        if !selection[..joint.rows].iter().any(|selected| *selected) {
            continue;
        }
        let marginal = marginal(joint, &selection)?;
        if marginal.size == 0 {
            continue;
        }
        let mut residual = [0.0; MAX_OBSERVATIONS];
        for row in 0..marginal.size {
            residual[row] = joint.residual[marginal.indices[row]];
        }
        let nis = marginal
            .factor
            .mahalanobis_leading(&residual, marginal.size)?;
        let accept = gate_limits[kind.index()].is_none_or(|limit| nis <= limit);
        diagnostics.blocks[kind.index()] = BlockDiagnostic {
            present: true,
            accepted: accept,
            dimension: marginal.size as u8,
            normalized_innovation_squared: nis,
        };
        if accept {
            for row in 0..joint.rows {
                accepted[row] |= selection[row];
            }
            diagnostics.accepted_rows += marginal.size as u8;
        }
    }

    condition_selected(joint, &accepted, considered, diagnostics, reset, gain)
}

/// Conditions an initialization likelihood without gates or considered coordinates.
/// No measurement kind is assigned to gravity or other initialization data.
/// The same common-factor algebra preserves all prior cross-covariances.
pub fn condition_unrestricted<const C: usize>(
    joint: &mut JointFactor<C>,
) -> Result<Correction, NumericalError> {
    let mut gain = [[0.0; MAX_OBSERVATIONS]; ERROR_DIM];
    let result = condition_initialization_with_gain(joint, &[false; ERROR_DIM], &mut gain)?;
    Ok(result.with_gain(gain))
}

/// Conditions one initialization likelihood while honoring explicitly considered
/// coordinates. Observation Jacobians and all prior cross-covariances remain.
pub(crate) fn condition_initialization<const C: usize>(
    joint: &mut JointFactor<C>,
    considered: &[bool; ERROR_DIM],
) -> Result<Posterior, NumericalError> {
    condition_initialization_with_gain(joint, considered, &mut [[0.0; 0]; ERROR_DIM])
}

fn condition_initialization_with_gain<const C: usize, const GAIN_COLUMNS: usize>(
    joint: &mut JointFactor<C>,
    considered: &[bool; ERROR_DIM],
    gain: &mut [[f32; GAIN_COLUMNS]; ERROR_DIM],
) -> Result<Posterior, NumericalError> {
    if joint.rows > MAX_OBSERVATIONS || joint.columns > C {
        return Err(NumericalError::InvalidDimension);
    }
    for row in 0..joint.rows {
        finite(joint.residual[row])?;
    }
    let mut selected = [false; MAX_OBSERVATIONS];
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
        gain,
    )
}

/// Orthogonalize accepted observations, then condition their scalar innovations.
/// The common columns retain prediction/observation noise correlation. Gating
/// used the original physical blocks before any row or residual was changed.
fn condition_selected<const C: usize, const GAIN_COLUMNS: usize>(
    joint: &mut JointFactor<C>,
    accepted: &[bool; MAX_OBSERVATIONS],
    considered: &[bool; ERROR_DIM],
    diagnostics: UpdateDiagnostics,
    reset: bool,
    gain: &mut [[f32; GAIN_COLUMNS]; ERROR_DIM],
) -> Result<Posterior, NumericalError> {
    // More observation rows than independent source columns cannot have an
    // invertible innovation covariance. Preserve this exact rank bound before
    // projection roundoff can create an apparent extra scalar innovation.
    let observations = usize::from(diagnostics.accepted_rows);
    let sources = (0..joint.columns)
        .filter(|&column| {
            (0..joint.rows).any(|row| accepted[row] && joint.observation[row][column] != 0.0)
        })
        .take(observations)
        .count();
    if sources < observations {
        return Err(NumericalError::Singular);
    }
    let mut delta = [0.0; ERROR_DIM];
    // Row combinations map scalar innovations back to the original residual
    // order. This keeps the public gain useful without 21 triangular solves.
    let mut combinations = [[0.0; GAIN_COLUMNS]; MAX_OBSERVATIONS];
    let mut residual = joint.residual;
    for row in 0..joint.rows {
        if GAIN_COLUMNS != 0 {
            combinations[row][row] = 1.0;
        }
    }
    for row in (0..joint.rows).rev() {
        if !accepted[row] {
            continue;
        }
        let variance = dot(
            &joint.observation[row][..joint.columns],
            &joint.observation[row][..joint.columns],
        );
        finite(variance)?;
        if variance <= 0.0 {
            if joint.observation[row][..joint.columns]
                .iter()
                .any(|value| *value != 0.0)
            {
                return Err(NumericalError::UnrepresentableCovariance);
            }
            return Err(NumericalError::Singular);
        }
        let inverse = 1.0 / variance;
        for state in 0..ERROR_DIM {
            if considered[state] {
                continue;
            }
            let cross = dot(
                &joint.error[state][..joint.columns],
                &joint.observation[row][..joint.columns],
            );
            let scalar_gain = if inverse.is_finite() {
                cross * inverse
            } else {
                cross / variance
            };
            finite(scalar_gain)?;
            delta[state] += scalar_gain * residual[row];
            if GAIN_COLUMNS != 0 {
                for original in 0..joint.rows {
                    gain[state][original] += scalar_gain * combinations[row][original];
                }
            }
            if scalar_gain != 0.0 {
                for column in 0..joint.columns {
                    joint.error[state][column] -= scalar_gain * joint.observation[row][column];
                }
            }
        }
        // Reorthogonalize only remaining accepted observation rows. Rejected
        // blocks contribute no information to the scalar sequence.
        for other in 0..row {
            if !accepted[other] {
                continue;
            }
            let mut total = 0.0;
            for _ in 0..2 {
                let cross = dot(
                    &joint.observation[other][..joint.columns],
                    &joint.observation[row][..joint.columns],
                );
                let projection = if inverse.is_finite() {
                    cross * inverse
                } else {
                    cross / variance
                };
                finite(projection)?;
                total += projection;
                if projection != 0.0 {
                    for column in 0..joint.columns {
                        joint.observation[other][column] -=
                            projection * joint.observation[row][column];
                    }
                }
            }
            residual[other] -= total * residual[row];
            if GAIN_COLUMNS != 0 {
                for original in 0..joint.rows {
                    combinations[other][original] -= total * combinations[row][original];
                }
            }
        }
    }
    for state in 0..ERROR_DIM {
        finite(delta[state])?;
        if GAIN_COLUMNS != 0 {
            for &value in &gain[state][..joint.rows] {
                finite(value)?;
            }
        }
    }
    if reset {
        reset_factor(&mut joint.error, joint.columns, &delta);
    }
    // Scalar projections produce Le - K Ly. Considered rows were left intact,
    // including their covariance with estimated coordinates. Apply any reset
    // before this single positive-factor compression.
    let mut correction = Posterior {
        delta,
        covariance: Udu::zero(),
        diagnostics,
    };
    Udu::factor_into(&mut joint.error, joint.columns, &mut correction.covariance)?;
    Ok(correction)
}

fn reset_factor<const C: usize>(
    factor: &mut [[f32; C]; ERROR_DIM],
    columns: usize,
    correction: &ErrorState,
) {
    for base in [6, 15] {
        let angle = [correction[base], correction[base + 1], correction[base + 2]];
        if angle == [0.0; 3] {
            continue;
        }
        let rotation = left_jacobian(angle);
        for column in 0..columns {
            let original = [
                factor[base][column],
                factor[base + 1][column],
                factor[base + 2][column],
            ];
            for r in 0..3 {
                factor[base + r][column] = (0..3).map(|c| rotation[r][c] * original[c]).sum();
            }
        }
    }
}

struct Marginal {
    factor: Udu<MAX_OBSERVATIONS>,
    indices: [usize; MAX_OBSERVATIONS],
    size: usize,
}

fn marginal<const C: usize>(
    joint: &JointFactor<C>,
    selected: &[bool; MAX_OBSERVATIONS],
) -> Result<Marginal, NumericalError> {
    let mut rows = [[0.0; C]; MAX_OBSERVATIONS];
    let mut indices = [0; MAX_OBSERVATIONS];
    let mut size = 0;
    for row in 0..joint.rows {
        if selected[row] {
            rows[size][..joint.columns].copy_from_slice(&joint.observation[row][..joint.columns]);
            indices[size] = row;
            size += 1;
        }
    }
    let mut result = Marginal {
        factor: Udu::zero(),
        indices,
        size,
    };
    if size != 0 {
        Udu::factor_leading_into(&mut rows, joint.columns, size, &mut result.factor)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_rank_bound_rejects_roundoff_innovations_across_physical_blocks() {
        for unrestricted in [false, true] {
            let mut joint = JointFactor::<8>::zero();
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
            joint.residual[..3].copy_from_slice(&[0.1, 0.2, 0.3]);
            joint.kinds[..3].copy_from_slice(&[
                MeasurementKind::GnssPosition,
                MeasurementKind::GnssVelocity,
                MeasurementKind::GyroTurn,
            ]);
            let result = if unrestricted {
                condition_unrestricted(&mut joint)
            } else {
                condition(&mut joint, [None; 4], &[false; ERROR_DIM])
            };
            assert!(matches!(result, Err(NumericalError::Singular)));
        }
    }

    #[test]
    fn scalar_conditioning_matches_dense_joint_oracle_across_units_and_considered_states() {
        const C: usize = 40;
        let units = [1.0e-12_f32, 1.0e-6, 1.0, 1.0e6, 1.0e12];
        for rows in [1, 2, 4, 10] {
            for wide_units in [false, true] {
                for consider in [false, true] {
                    let mut joint = JointFactor::<C>::zero();
                    joint.rows = rows;
                    joint.columns = C;
                    let state_units: [f32; ERROR_DIM] =
                        core::array::from_fn(|i| if wide_units { units[i % 5] } else { 1.0 });
                    let observation_units: [f32; MAX_OBSERVATIONS] = core::array::from_fn(|i| {
                        if wide_units {
                            units[(3 * i + 2) % 5]
                        } else {
                            1.0
                        }
                    });
                    let base: [[f32; C]; ERROR_DIM] = core::array::from_fn(|r| {
                        core::array::from_fn(|c| {
                            if c == r {
                                1.0 + 0.07 * r as f32
                            } else if c < ERROR_DIM {
                                0.008 * ((r + 3 * c) as i32 % 11 - 5) as f32
                            } else if c >= 31 {
                                0.01 * ((2 * r + c) as i32 % 7 - 3) as f32
                            } else {
                                0.0
                            }
                        })
                    });
                    for r in 0..ERROR_DIM {
                        for c in 0..C {
                            joint.error[r][c] = base[r][c] * state_units[r];
                        }
                    }
                    for r in 0..rows {
                        for c in 0..C {
                            let mut value =
                                0.6 * base[(2 * r + 1) % ERROR_DIM][c] + 0.15 * base[r + 9][c];
                            if c == 21 + r {
                                value += 0.3;
                            }
                            if c == 31 {
                                value += 0.2;
                            }
                            joint.observation[r][c] = value * observation_units[r];
                        }
                        joint.residual[r] = 0.02 * (r + 1) as f32 * observation_units[r];
                        joint.kinds[r] = MeasurementKind::ALL[r % 4];
                    }
                    let considered: [bool; ERROR_DIM] =
                        core::array::from_fn(|i| consider && i % 7 == 0);
                    // The independent f64 oracle rescales units before solving
                    // its dense covariance; no production factor/update routine
                    // participates in this calculation.
                    let e: [[f64; C]; ERROR_DIM] = core::array::from_fn(|r| {
                        joint.error[r].map(|x| f64::from(x) / f64::from(state_units[r]))
                    });
                    let y: [[f64; C]; MAX_OBSERVATIONS] = core::array::from_fn(|r| {
                        joint.observation[r].map(|x| f64::from(x) / f64::from(observation_units[r]))
                    });
                    let residual: [f64; MAX_OBSERVATIONS] = core::array::from_fn(|r| {
                        f64::from(joint.residual[r]) / f64::from(observation_units[r])
                    });
                    let mut lower = [[0.0_f64; MAX_OBSERVATIONS]; MAX_OBSERVATIONS];
                    for i in 0..rows {
                        for j in 0..=i {
                            let mut value: f64 = (0..C).map(|k| y[i][k] * y[j][k]).sum();
                            for k in 0..j {
                                value -= lower[i][k] * lower[j][k];
                            }
                            lower[i][j] = if i == j {
                                crate::float::sqrt(value)
                            } else {
                                value / lower[j][j]
                            };
                        }
                    }
                    let mut expected_gain = [[0.0_f64; MAX_OBSERVATIONS]; ERROR_DIM];
                    let mut posterior_factor = e;
                    for state in 0..ERROR_DIM {
                        if considered[state] {
                            continue;
                        }
                        let mut solved = [0.0_f64; MAX_OBSERVATIONS];
                        for i in 0..rows {
                            let mut value: f64 = (0..C).map(|k| e[state][k] * y[i][k]).sum();
                            for j in 0..i {
                                value -= lower[i][j] * solved[j];
                            }
                            solved[i] = value / lower[i][i];
                        }
                        for i in (0..rows).rev() {
                            let mut value = solved[i];
                            for j in i + 1..rows {
                                value -= lower[j][i] * expected_gain[state][j];
                            }
                            expected_gain[state][i] = value / lower[i][i];
                        }
                        for c in 0..C {
                            posterior_factor[state][c] -= (0..rows)
                                .map(|r| expected_gain[state][r] * y[r][c])
                                .sum::<f64>();
                        }
                    }
                    let actual = condition(&mut joint, [None; 4], &considered).unwrap();
                    let covariance = actual.covariance.to_covariance();
                    for i in 0..ERROR_DIM {
                        let expected_delta: f64 =
                            (0..rows).map(|r| expected_gain[i][r] * residual[r]).sum();
                        let delta = f64::from(actual.delta[i]) / f64::from(state_units[i]);
                        assert!((delta - expected_delta).abs() < 3.0e-6);
                        for r in 0..rows {
                            let gain = f64::from(actual.gain[i][r])
                                * f64::from(observation_units[r])
                                / f64::from(state_units[i]);
                            assert!((gain - expected_gain[i][r]).abs() < 3.0e-6);
                        }
                        for j in 0..ERROR_DIM {
                            let expected: f64 = (0..C)
                                .map(|k| posterior_factor[i][k] * posterior_factor[j][k])
                                .sum();
                            let value = f64::from(covariance[i][j])
                                / (f64::from(state_units[i]) * f64::from(state_units[j]));
                            assert!((value - expected).abs() < 3.0e-6 * (1.0 + expected.abs()));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn reset_before_factorization_preserves_all_posterior_cross_covariances() {
        let original = condition(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        let reset = super::super::state::reset_jacobian(&original.delta);
        let prior = original.covariance.to_covariance();
        let actual = condition_navigation(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        assert_eq!(actual.delta, original.delta);
        let posterior = actual.covariance.to_covariance();
        for i in 0..ERROR_DIM {
            for j in 0..ERROR_DIM {
                let mut expected = 0.0_f64;
                for k in 0..ERROR_DIM {
                    for l in 0..ERROR_DIM {
                        expected += f64::from(reset[i][k])
                            * f64::from(prior[k][l])
                            * f64::from(reset[j][l]);
                    }
                }
                assert!((f64::from(posterior[i][j]) - expected).abs() < 1.0e-6);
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
            assert!(actual.gain[state][0].is_finite());
            // The subnormal innovation variance has reduced relative precision.
            assert!((actual.delta[state] - expected.delta[state]).abs() < 3.0e-5);
            assert!((actual.gain[state][0] * 1.0e-20 - expected.gain[state][0]).abs() < 3.0e-5);
        }
    }

    fn example() -> JointFactor<25> {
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
    fn direct_tilt_observation() -> JointFactor<23> {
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

    fn prior_covariance<const C: usize>(joint: &JointFactor<C>) -> [[f64; ERROR_DIM]; ERROR_DIM] {
        core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                (0..joint.columns)
                    .map(|k| f64::from(joint.error[i][k]) * f64::from(joint.error[j][k]))
                    .sum()
            })
        })
    }

    fn assert_matches_dense_two_row_conditioning(
        original: &JointFactor<25>,
        result: &Correction,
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
                assert!((f64::from(result.gain[i][j]) - expected_gain[i][j]).abs() < 1.0e-6);
            }
            let expected_delta = expected_gain[i][0] * f64::from(original.residual[0])
                + expected_gain[i][1] * f64::from(original.residual[1]);
            assert!((f64::from(result.delta[i]) - expected_delta).abs() < 1.0e-6);
        }
        let prior = prior_covariance(original);
        let posterior = result.covariance.to_covariance();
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
                assert!((f64::from(posterior[i][j]) - expected).abs() < 1.0e-6);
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
        let posterior = result.covariance.to_covariance();
        for state in [0, 12, 15] {
            let expected_gain = prior[state][15] / innovation_variance;
            let expected_delta = expected_gain * f64::from(original.residual[0]);
            let expected_variance =
                prior[state][state] - prior[state][15].powi(2) / innovation_variance;
            assert_ne!(result.delta[state], 0.0);
            assert!((f64::from(result.gain[state][0]) - expected_gain).abs() < 3e-7);
            assert!((f64::from(result.delta[state]) - expected_delta).abs() < 3e-7);
            assert!((f64::from(posterior[state][state]) - expected_variance).abs() < 3e-7);
            assert!(f64::from(posterior[state][state]) < prior[state][state]);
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
        let posterior = result.covariance.to_covariance();
        for state in 0..ERROR_DIM {
            if ![0, 12, 15].contains(&state) {
                assert_eq!(result.gain[state], [0.0; MAX_OBSERVATIONS]);
                assert_eq!(result.delta[state], 0.0);
                assert!((f64::from(posterior[state][state]) - prior[state][state]).abs() < 2e-7);
            }
        }
    }

    #[test]
    fn simultaneous_ordinary_and_turn_observations_use_full_joint_conditioning() {
        let original = example();
        let result = condition(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        assert_ne!(result.gain[0][1], 0.0);
        assert_ne!(result.gain[15][0], 0.0);
        assert_matches_dense_two_row_conditioning(&original, &result, &[false; ERROR_DIM]);
    }

    #[test]
    fn measurement_labels_do_not_change_ungated_gains() {
        let mut relabeled = example();
        relabeled.kinds[..relabeled.rows].fill(MeasurementKind::GyroTurn);
        let a = condition(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        let b = condition(&mut relabeled, [None; 4], &[false; ERROR_DIM]).unwrap();
        assert_eq!(a.gain, b.gain);
        assert_eq!(a.delta, b.delta);
        assert_eq!(a.covariance.to_covariance(), b.covariance.to_covariance());
    }

    #[test]
    fn physical_row_permutation_does_not_change_joint_conditioning() {
        let mut permuted = example();
        permuted.observation.swap(0, 1);
        permuted.residual.swap(0, 1);
        permuted.kinds.swap(0, 1);
        let a = condition(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        let b = condition(&mut permuted, [None; 4], &[false; ERROR_DIM]).unwrap();
        let pa = a.covariance.to_covariance();
        let pb = b.covariance.to_covariance();
        for i in 0..ERROR_DIM {
            assert!((a.delta[i] - b.delta[i]).abs() < 2.0e-6);
            for row in 0..2 {
                assert!((a.gain[i][row] - b.gain[i][1 - row]).abs() < 2.0e-6);
            }
            for j in 0..ERROR_DIM {
                assert!((pa[i][j] - pb[i][j]).abs() < 2.0e-6);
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
        for row in &result.gain {
            assert_eq!(row[0], 0.0);
            assert_eq!(row[2], 0.0);
        }
        let mut turn_only = example();
        turn_only.observation.swap(0, 1);
        turn_only.residual.swap(0, 1);
        turn_only.kinds.swap(0, 1);
        turn_only.rows = 1;
        let expected = condition(&mut turn_only, [None; 4], &[false; ERROR_DIM]).unwrap();
        assert_eq!(result.delta, expected.delta);
        assert_eq!(
            result.covariance.to_covariance(),
            expected.covariance.to_covariance()
        );
        assert_ne!(result.delta[0], 0.0);
    }

    #[test]
    fn considered_coordinates_preserve_mean_and_variance_with_consistent_cross_covariance() {
        let original = example();
        let prior = prior_covariance(&original);
        for state in [0, 15] {
            let mut considered = [false; ERROR_DIM];
            considered[state] = true;
            let result = condition(&mut example(), [None; 4], &considered).unwrap();
            assert_eq!(result.gain[state], [0.0; MAX_OBSERVATIONS]);
            assert_eq!(result.delta[state], 0.0);
            let posterior = result.covariance.to_covariance();
            assert!((f64::from(posterior[state][state]) - prior[state][state]).abs() < 2e-7);
            assert!((0..ERROR_DIM).any(|other| {
                (f64::from(posterior[state][other]) - prior[state][other]).abs() > 1e-6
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
        assert_eq!(result.delta, [0.0; ERROR_DIM]);
        assert_eq!(result.diagnostics.accepted_rows, 0);
        let posterior = result.covariance.to_covariance();
        for i in 0..ERROR_DIM {
            for j in 0..ERROR_DIM {
                assert!((f64::from(posterior[i][j]) - prior[i][j]).abs() < 2e-7);
            }
        }
    }

    #[test]
    fn initialization_and_ungated_update_share_the_same_joint_algebra() {
        let ordinary = condition(&mut example(), [None; 4], &[false; ERROR_DIM]).unwrap();
        let initialization = condition_unrestricted(&mut example()).unwrap();
        assert_eq!(ordinary.gain, initialization.gain);
        assert_eq!(ordinary.delta, initialization.delta);
        assert_eq!(
            ordinary.covariance.to_covariance(),
            initialization.covariance.to_covariance()
        );
    }
}

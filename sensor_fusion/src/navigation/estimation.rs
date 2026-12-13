//! A joint interval correction with semantic measurement permissions.
//!
//! State and residual rows share latent columns. This retains the correlation
//! between prediction, GNSS lever velocity, rear-axle velocity and gyro-turn
//! whenever they use the same physical IMU sample. Permissions are applied to
//! original measurement blocks before any factorization mixes residual rows.

use super::covariance::{NumericalError, Udu, dot, finite};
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

/// Correction permissions; both phases use the same state and covariance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Only qualified gyro-turn observations refine mounting tilt.
    CoarseAlignment,
    /// Ordinary observations may also refine mounting tilt.
    Navigation,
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
    /// Gain in the original semantic row order; forbidden entries are zero.
    pub gain: [[f32; MAX_OBSERVATIONS]; ERROR_DIM],
    pub diagnostics: UpdateDiagnostics,
}

/// Conditions the predicted error on the accepted residual blocks.
///
/// `gate_limits` contains per-block chi-square thresholds supplied by the
/// profile; `None` disables statistical editing for that block. A considered
/// coordinate has zero mean correction but retains its prior uncertainty and
/// correlations. Input errors leave the caller's persistent state untouched.
/// The temporary `joint.error` workspace is consumed during factorization.
pub fn condition<const C: usize>(
    joint: &mut JointFactor<C>,
    phase: Phase,
    gate_limits: [Option<f32>; 4],
    considered: &[bool; ERROR_DIM],
) -> Result<Correction, NumericalError> {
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

    let mut gain = [[0.0; MAX_OBSERVATIONS]; ERROR_DIM];
    // Ordinary state rows always exclude turn observations. Mounting tilt has
    // its own marginal: T during coarse alignment and O ∪ T during navigation.
    for tilt_group in [false, true] {
        let mut selection = [false; MAX_OBSERVATIONS];
        for row in 0..joint.rows {
            let turn = joint.kinds[row] == MeasurementKind::GyroTurn;
            let permitted = if tilt_group {
                phase == Phase::Navigation || turn
            } else {
                !turn
            };
            selection[row] = accepted[row] && permitted;
        }
        let marginal = marginal(joint, &selection)?;
        if marginal.size == 0 {
            continue;
        }
        for state_row in 0..ERROR_DIM {
            let mount_tilt = state_row == 15 || state_row == 16;
            if considered[state_row] || mount_tilt != tilt_group {
                continue;
            }
            let mut rhs = [0.0; MAX_OBSERVATIONS];
            for row in 0..marginal.size {
                rhs[row] = dot(
                    &joint.error[state_row][..joint.columns],
                    &joint.observation[marginal.indices[row]][..joint.columns],
                );
                finite(rhs[row])?;
            }
            let solved = marginal.factor.solve_leading(&rhs, marginal.size)?;
            for row in 0..marginal.size {
                gain[state_row][marginal.indices[row]] = solved[row];
            }
        }
    }

    finish(joint, &gain, diagnostics)
}

/// Conditions a genuine initialization likelihood before phase permissions apply.
/// No measurement kind is assigned to gravity or other initialization data.
/// The same common-factor algebra preserves all prior cross-covariances.
pub fn condition_unrestricted<const C: usize>(
    joint: &mut JointFactor<C>,
) -> Result<Correction, NumericalError> {
    if joint.rows > MAX_OBSERVATIONS || joint.columns > C {
        return Err(NumericalError::InvalidDimension);
    }
    for row in 0..joint.rows {
        finite(joint.residual[row])?;
    }
    let mut selected = [false; MAX_OBSERVATIONS];
    selected[..joint.rows].fill(true);
    let marginal = marginal(joint, &selected)?;
    let mut gain = [[0.0; MAX_OBSERVATIONS]; ERROR_DIM];
    for state in 0..ERROR_DIM {
        let mut cross = [0.0; MAX_OBSERVATIONS];
        for row in 0..joint.rows {
            cross[row] = dot(
                &joint.error[state][..joint.columns],
                &joint.observation[row][..joint.columns],
            );
        }
        gain[state] = marginal.factor.solve_leading(&cross, joint.rows)?;
    }
    finish(
        joint,
        &gain,
        UpdateDiagnostics {
            accepted_rows: joint.rows as u8,
            ..UpdateDiagnostics::default()
        },
    )
}

fn finish<const C: usize>(
    joint: &mut JointFactor<C>,
    gain: &[[f32; MAX_OBSERVATIONS]; ERROR_DIM],
    diagnostics: UpdateDiagnostics,
) -> Result<Correction, NumericalError> {
    let mut delta = [0.0; ERROR_DIM];
    for i in 0..ERROR_DIM {
        delta[i] = dot(&gain[i][..joint.rows], &joint.residual[..joint.rows]);
        finite(delta[i])?;
        for column in 0..joint.columns {
            let mut correction = 0.0;
            for row in 0..joint.rows {
                correction += gain[i][row] * joint.observation[row][column];
            }
            joint.error[i][column] -= correction;
        }
    }
    // Covariance of the actual restricted estimator, not the unrestricted
    // Schur complement: (Le - K Ly)(Le - K Ly)ᵀ.
    let mut correction = Correction {
        delta,
        covariance: Udu::zero(),
        gain: *gain,
        diagnostics,
    };
    Udu::factor_into(&mut joint.error, joint.columns, &mut correction.covariance)?;
    Ok(correction)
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
    Udu::factor_into(&mut rows, joint.columns, &mut result.factor)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> JointFactor<25> {
        let mut result = JointFactor::zero();
        result.rows = 2;
        result.columns = 25;
        for i in 0..ERROR_DIM {
            result.error[i][i] = 0.2 + 0.03 * i as f32;
        }
        result.kinds[0] = MeasurementKind::GnssVelocity;
        result.kinds[1] = MeasurementKind::GyroTurn;
        result.observation[0][0] = 0.4;
        result.observation[0][15] = 0.5;
        result.observation[0][16] = -0.1;
        result.observation[0][21] = 0.3;
        result.observation[1][0] = 0.2;
        result.observation[1][15] = 0.7;
        result.observation[1][16] = 0.4;
        result.observation[1][21] = 0.1; // Common noise, not independent copies.
        result.observation[1][22] = 0.2;
        result.residual[0] = 0.15;
        result.residual[1] = -0.2;
        result
    }

    #[test]
    fn turn_corrects_only_mount_tilt_and_keeps_nuisance_uncertainty() {
        let mut joint = example();
        joint.kinds[0] = MeasurementKind::GyroTurn;
        let result = condition(
            &mut joint,
            Phase::Navigation,
            [None; 4],
            &[false; ERROR_DIM],
        )
        .unwrap();
        assert_ne!(result.delta[15], 0.0);
        assert_ne!(result.delta[16], 0.0);
        let prior = example();
        let p = result.covariance.to_covariance();
        for i in 0..ERROR_DIM {
            if i != 15 && i != 16 {
                assert_eq!(result.delta[i], 0.0);
                assert!((p[i][i] - prior.error[i][i].powi(2)).abs() < 2.0e-7);
            }
        }
    }

    #[test]
    fn restricted_gain_uses_allowed_marginal_and_actual_error_covariance() {
        for phase in [Phase::CoarseAlignment, Phase::Navigation] {
            let original = example();
            let mut joint = example();
            let result = condition(&mut joint, phase, [None; 4], &[false; ERROR_DIM]).unwrap();
            let mut s = [[0.0_f64; 2]; 2];
            let mut cross = [[0.0_f64; 2]; ERROR_DIM];
            for i in 0..2 {
                for j in 0..2 {
                    s[i][j] = (0..25)
                        .map(|k| {
                            original.observation[i][k] as f64 * original.observation[j][k] as f64
                        })
                        .sum();
                }
                for j in 0..ERROR_DIM {
                    cross[j][i] = (0..25)
                        .map(|k| original.error[j][k] as f64 * original.observation[i][k] as f64)
                        .sum();
                }
            }
            let mut expected_gain = [[0.0_f64; 2]; ERROR_DIM];
            for i in 0..ERROR_DIM {
                if i == 15 || i == 16 {
                    if phase == Phase::CoarseAlignment {
                        expected_gain[i][1] = cross[i][1] / s[1][1];
                    } else {
                        let determinant = s[0][0] * s[1][1] - s[0][1] * s[1][0];
                        expected_gain[i][0] =
                            (cross[i][0] * s[1][1] - cross[i][1] * s[1][0]) / determinant;
                        expected_gain[i][1] =
                            (cross[i][1] * s[0][0] - cross[i][0] * s[0][1]) / determinant;
                    }
                } else {
                    expected_gain[i][0] = cross[i][0] / s[0][0];
                }
                for j in 0..2 {
                    assert!((result.gain[i][j] as f64 - expected_gain[i][j]).abs() < 1.0e-6);
                }
            }
            let p = result.covariance.to_covariance();
            for i in 0..ERROR_DIM {
                for j in 0..ERROR_DIM {
                    let mut expected: f64 = (0..25)
                        .map(|k| original.error[i][k] as f64 * original.error[j][k] as f64)
                        .sum();
                    for a in 0..2 {
                        expected -=
                            expected_gain[i][a] * cross[j][a] + cross[i][a] * expected_gain[j][a];
                        for b in 0..2 {
                            expected += expected_gain[i][a] * s[a][b] * expected_gain[j][b];
                        }
                    }
                    assert!((p[i][j] as f64 - expected).abs() < 1.0e-6);
                }
            }
        }
    }

    #[test]
    fn physical_row_permutation_does_not_change_result() {
        let mut original = example();
        let mut permuted = example();
        permuted.observation.swap(0, 1);
        permuted.residual.swap(0, 1);
        permuted.kinds.swap(0, 1);
        let a = condition(
            &mut original,
            Phase::CoarseAlignment,
            [None; 4],
            &[false; ERROR_DIM],
        )
        .unwrap();
        let b = condition(
            &mut permuted,
            Phase::CoarseAlignment,
            [None; 4],
            &[false; ERROR_DIM],
        )
        .unwrap();
        assert_eq!(a.delta, b.delta);
        let pa = a.covariance.to_covariance();
        let pb = b.covariance.to_covariance();
        for i in 0..ERROR_DIM {
            for j in 0..ERROR_DIM {
                assert!((pa[i][j] - pb[i][j]).abs() < 2.0e-7);
            }
        }
    }

    #[test]
    fn gates_remove_whole_blocks_before_recomputing_gains() {
        let mut joint = example();
        joint.residual[0] = 100.0;
        let result = condition(
            &mut joint,
            Phase::Navigation,
            [None, Some(9.0), None, None],
            &[false; ERROR_DIM],
        )
        .unwrap();
        assert!(!result.diagnostics.blocks[MeasurementKind::GnssVelocity.index()].accepted);
        assert!(result.diagnostics.blocks[MeasurementKind::GyroTurn.index()].accepted);
        assert_eq!(result.diagnostics.accepted_rows, 1);
        for row in &result.gain {
            assert_eq!(row[0], 0.0);
        }
        assert_eq!(result.delta[0], 0.0);
        assert_ne!(result.delta[15], 0.0);
    }

    #[test]
    fn no_measurements_only_refactors_prediction_and_considered_rows_retain_variance() {
        let mut joint = example();
        joint.rows = 0;
        let expected = joint.error[15][15].powi(2);
        let result = condition(
            &mut joint,
            Phase::Navigation,
            [None; 4],
            &[false; ERROR_DIM],
        )
        .unwrap();
        assert_eq!(result.delta, [0.0; ERROR_DIM]);
        assert!((result.covariance.variances()[15] - expected).abs() < 2.0e-7);
        let mut considered = [false; ERROR_DIM];
        considered[15] = true;
        let result = condition(&mut example(), Phase::Navigation, [None; 4], &considered).unwrap();
        assert_eq!(result.delta[15], 0.0);
        assert!((result.covariance.variances()[15] - expected).abs() < 2.0e-7);
    }
}

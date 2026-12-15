//! Derived car-attitude uncertainty at one independent-ensemble checkpoint.
//!
//! The three components are left SO(3) rotation errors about the fixed anchor's
//! north/east/down axes, in radians. They are not Euler-angle differences.

use super::{
    ANCHOR, ConsistencyAccumulator, NavigationSnapshot, quat_conj, quat_mul, quaternion_matrix,
    rotation_error, state_error,
};
use crate::eval::consistency_stats::{
    CoordinateSummary, CovarianceFailure, NeesSummary, STATE_DIMENSION,
};
use crate::synthetic::rigid_body::ned_to_ecef;
use serde::Serialize;

const GROUP: &str = "car_attitude_fixed_ned";
type JointMatrix = [[f64; STATE_DIMENSION]; STATE_DIMENSION];
type RotationMatrix = [[f64; 3]; 3];

/// Only the derived marginal is reported; other transformed coordinates are
/// retained internally so full-covariance validation is unchanged.
#[derive(Clone, Debug, Serialize)]
pub struct CarAttitudeSummary {
    pub attempted_runs: usize,
    pub valid_runs: usize,
    pub failed_runs: usize,
    /// Coordinates 6..9 of the transformed state; components are north/east/down.
    pub coordinates: [CoordinateSummary; 3],
    pub nees: NeesSummary,
}

#[derive(Clone, Debug)]
pub struct CarAttitudeAccumulator {
    inner: ConsistencyAccumulator,
    ecef_to_ned: RotationMatrix,
}

impl Default for CarAttitudeAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl CarAttitudeAccumulator {
    pub fn new() -> Self {
        let c_en = ned_to_ecef(ANCHOR[0], ANCHOR[1]).expect("valid fixed campaign anchor");
        Self {
            inner: ConsistencyAccumulator::new(),
            ecef_to_ned: std::array::from_fn(|i| std::array::from_fn(|j| c_en[j][i])),
        }
    }

    /// Observe one independent run at the same epoch as the supplied truth.
    /// Failed pairs count as attempts and are never regularized or partially used.
    pub fn observe(
        &mut self,
        snapshot: &NavigationSnapshot,
        truth: &[f64; 23],
    ) -> Result<(), CovarianceFailure> {
        let estimate = snapshot.state.to_array();
        let mut error = state_error(truth, &estimate);
        error[6..9].copy_from_slice(&car_error(truth, &estimate, &self.ecef_to_ned));
        let covariance = std::array::from_fn(|i| {
            std::array::from_fn(|j| f64::from(snapshot.covariance[(i, j)]))
        });
        let jacobian = car_jacobian(&estimate, &self.ecef_to_ned);
        self.inner
            .observe(&error, &transform_covariance(&jacobian, &covariance))
    }

    pub fn summarize(&self) -> CarAttitudeSummary {
        let summary = self.inner.summarize();
        let coordinates = std::array::from_fn(|i| {
            let mut coordinate = summary.coordinates[6 + i].clone();
            coordinate.group = GROUP;
            coordinate
        });
        let mut nees = summary.blocks[2].clone();
        nees.group = GROUP;
        CarAttitudeSummary {
            attempted_runs: summary.attempted_runs,
            valid_runs: summary.valid_runs,
            failed_runs: summary.failed_runs,
            coordinates,
            nees,
        }
    }
}

fn car_quaternion(state: &[f64; 23]) -> [f64; 4] {
    let q_es: [f64; 4] = state[6..10].try_into().unwrap();
    let q_cs: [f64; 4] = state[16..20].try_into().unwrap();
    // Legacy quaternion helpers accept zero as an absent seed. Zero is not valid
    // truth for a covariance test; make the accumulator count it as a failure.
    if q_es == [0.0; 4] || q_cs == [0.0; 4] {
        return [f64::NAN; 4];
    }
    quat_mul(q_es, quat_conj(q_cs))
}

fn car_error(truth: &[f64; 23], estimate: &[f64; 23], c_ne: &RotationMatrix) -> [f64; 3] {
    let error_ecef = rotation_error(car_quaternion(truth), car_quaternion(estimate));
    std::array::from_fn(|i| (0..3).map(|j| c_ne[i][j] * error_ecef[j]).sum())
}

/// q_ec = q_es q_cs^-1, so the first-order left rotation error is
/// delta_theta_nc = C_ne delta_theta_es - C_nc,est delta_psi_cs.
/// Keeping the mounting rows makes this change of 21 coordinates invertible.
fn car_jacobian(estimate: &[f64; 23], c_ne: &RotationMatrix) -> JointMatrix {
    let c_ec = quaternion_matrix(car_quaternion(estimate)).unwrap_or([[f64::NAN; 3]; 3]);
    let c_nc: RotationMatrix = std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).map(|k| c_ne[i][k] * c_ec[k][j]).sum())
    });
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if (6..9).contains(&i) {
                if (6..9).contains(&j) {
                    c_ne[i - 6][j - 6]
                } else if (15..18).contains(&j) {
                    -c_nc[i - 6][j - 15]
                } else {
                    0.0
                }
            } else if i == j {
                1.0
            } else {
                0.0
            }
        })
    })
}

/// Preserve every cross-covariance through J P J^T. In particular, the derived
/// attitude variance includes both sensor/mount cross terms with their signs.
fn transform_covariance(jacobian: &JointMatrix, covariance: &JointMatrix) -> JointMatrix {
    let left: JointMatrix = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (0..STATE_DIMENSION)
                .map(|k| jacobian[i][k] * covariance[k][j])
                .sum()
        })
    });
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (0..STATE_DIMENSION)
                .map(|k| left[i][k] * jacobian[j][k])
                .sum()
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::gnss_ins::quat_from_rpy_deg;
    use sensor_fusion::navigation::{NominalState, Phase};
    use stack_algebra::Matrix;

    fn estimate_state() -> [f64; 23] {
        let mut state = [0.0; 23];
        state[0] = 6_378_137.0;
        state[6..10].copy_from_slice(&quat_from_rpy_deg(24.0, -17.0, 103.0));
        state[16..20].copy_from_slice(&quat_from_rpy_deg(-8.0, 5.0, 19.0));
        state[21] = 1.4;
        state[22] = 1.5;
        state
    }

    fn exp_rotation(vector: [f64; 3]) -> [f64; 4] {
        let angle = vector.iter().map(|v| v * v).sum::<f64>().sqrt();
        let scale = if angle == 0.0 {
            0.5
        } else {
            (0.5 * angle).sin() / angle
        };
        [
            (0.5 * angle).cos(),
            scale * vector[0],
            scale * vector[1],
            scale * vector[2],
        ]
    }

    #[test]
    fn car_jacobian_matches_exact_left_rotation_finite_differences() {
        let accumulator = CarAttitudeAccumulator::new();
        let estimate = estimate_state();
        let jacobian = car_jacobian(&estimate, &accumulator.ecef_to_ned);
        let step = 1e-6;
        for column in [6, 7, 8, 15, 16, 17] {
            let (start, component) = if column < 9 {
                (6, column - 6)
            } else {
                (16, column - 15)
            };
            let q = estimate[start..start + 4].try_into().unwrap();
            let mut plus = estimate;
            let mut minus = estimate;
            let mut perturbation = [0.0; 3];
            perturbation[component] = step;
            plus[start..start + 4].copy_from_slice(&quat_mul(exp_rotation(perturbation), q));
            minus[start..start + 4]
                .copy_from_slice(&quat_mul(exp_rotation(perturbation.map(|v| -v)), q));
            let plus_error = car_error(&plus, &estimate, &accumulator.ecef_to_ned);
            let minus_error = car_error(&minus, &estimate, &accumulator.ecef_to_ned);
            for axis in 0..3 {
                let derivative = (plus_error[axis] - minus_error[axis]) / (2.0 * step);
                assert!(
                    (derivative - jacobian[6 + axis][column]).abs() < 1e-8,
                    "axis {axis}, column {column}: finite difference {derivative}, Jacobian {}",
                    jacobian[6 + axis][column]
                );
            }
        }
        for (i, row) in jacobian.iter().enumerate() {
            if !(6..9).contains(&i) {
                for (j, value) in row.iter().enumerate() {
                    assert_eq!(*value, if i == j { 1.0 } else { 0.0 });
                }
            }
        }
    }

    #[test]
    fn car_uncertainty_and_nees_require_sensor_mount_cross_covariance() {
        let state = NominalState::from_array(estimate_state()).unwrap();
        let estimate = state.to_array();
        let c_ec = quaternion_matrix(car_quaternion(&estimate)).unwrap();
        let variance = 1e-4;
        for correlation in [-0.8, 0.8] {
            let mut full = CarAttitudeAccumulator::new();
            let mut independent = CarAttitudeAccumulator::new();
            let mut covariance: JointMatrix = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    if i != j {
                        0.0
                    } else if (6..9).contains(&i) || (15..18).contains(&i) {
                        variance
                    } else {
                        1.0
                    }
                })
            });
            for (i, row) in c_ec.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    let cross = correlation * variance * value;
                    covariance[6 + i][15 + j] = cross;
                    covariance[15 + j][6 + i] = cross;
                }
            }
            let car_variance = 2.0 * variance * (1.0 - correlation);
            let sigma = car_variance.sqrt();
            let error_ned = [sigma, -sigma, sigma];
            let error_ecef = std::array::from_fn(|i| {
                (0..3).map(|j| full.ecef_to_ned[j][i] * error_ned[j]).sum()
            });
            let mut truth = estimate;
            truth[6..10].copy_from_slice(&quat_mul(
                exp_rotation(error_ecef),
                estimate[6..10].try_into().unwrap(),
            ));
            let mut snapshot = NavigationSnapshot {
                epoch_s: 1.0,
                state,
                covariance: Matrix::from_rows(covariance.map(|row| row.map(|v| v as f32))),
                phase: Phase::Navigation,
            };
            full.observe(&snapshot, &truth).unwrap();
            for i in 0..3 {
                for j in 0..3 {
                    snapshot.covariance[(6 + i, 15 + j)] = 0.0;
                    snapshot.covariance[(15 + j, 6 + i)] = 0.0;
                }
            }
            independent.observe(&snapshot, &truth).unwrap();
            let full = full.summarize();
            let independent = independent.summarize();
            assert!((full.nees.normalized_mean_nees.unwrap() - 1.0).abs() < 2e-6);
            assert!(
                (independent.nees.normalized_mean_nees.unwrap() - (1.0 - correlation)).abs() < 2e-6
            );
            for coordinate in full.coordinates {
                assert_eq!(coordinate.group, GROUP);
                assert!((coordinate.predicted_rms_uncertainty.unwrap() / sigma - 1.0).abs() < 2e-6);
            }
        }
    }

    #[test]
    fn invalid_pairs_are_counted_in_the_derived_summary() {
        let state = NominalState::from_array(estimate_state()).unwrap();
        let mut snapshot = NavigationSnapshot {
            epoch_s: 1.0,
            state,
            covariance: Matrix::eye(),
            phase: Phase::Navigation,
        };
        let mut accumulator = CarAttitudeAccumulator::new();
        accumulator.observe(&snapshot, &state.to_array()).unwrap();
        snapshot.covariance[(0, 0)] = -1.0;
        assert!(accumulator.observe(&snapshot, &state.to_array()).is_err());
        let summary = accumulator.summarize();
        assert_eq!(summary.attempted_runs, 2);
        assert_eq!(summary.valid_runs, 1);
        assert_eq!(summary.failed_runs, 1);
        assert_eq!(summary.coordinates.len(), 3);
        assert_eq!(summary.nees.dimensions, 3);
    }
}

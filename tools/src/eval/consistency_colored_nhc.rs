//! Independent synthetic colored rear velocity. The stationary OU samples
//! change physical position, velocity and acceleration, so GNSS and IMU see
//! the same motion rather than an added fictitious constraint measurement.
use super::{Scenario, gaussian, trajectory};
use crate::synthetic::rigid_body::RigidBodySample;
use rand::{SeedableRng, rngs::StdRng};
use stack_algebra::{Matrix, Vector};

const TRUTH_STD_MPS: [f64; 2] = [0.2, 0.1];
const TRUTH_CORRELATION_S: [f64; 2] = [10., 5.];

pub(super) struct ColoredNhcTruth {
    residual: [f64; 2],
    displacement_e: Vector<3, f64>,
    rng: StdRng,
}

impl ColoredNhcTruth {
    pub fn new(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed ^ 0x9e37_79b9_7f4a_7c15);
        let residual = TRUTH_STD_MPS.map(|sigma| sigma * gaussian(&mut rng));
        Self {
            residual,
            displacement_e: Vector::zeros(),
            rng,
        }
    }

    fn advance_residual(&mut self, dt: f64) -> [f64; 2] {
        for axis in 0..2 {
            let phi = (-dt / TRUTH_CORRELATION_S[axis]).exp();
            self.residual[axis] = phi * self.residual[axis]
                + TRUTH_STD_MPS[axis] * (1. - phi * phi).sqrt() * gaussian(&mut self.rng);
        }
        self.residual
    }

    fn velocity(motion: &RigidBodySample, residual: [f64; 2]) -> Vector<3, f64> {
        Matrix::from_rows(motion.car_to_ecef) * Vector::from_array([0., residual[0], residual[1]])
    }

    pub fn initial(&self, scenario: Scenario) -> RigidBodySample {
        let mut motion = trajectory(scenario, 0.);
        motion.reference.velocity_ecef_mps =
            (Vector::from_array(motion.reference.velocity_ecef_mps)
                + Self::velocity(&motion, self.residual))
            .into_array();
        motion
    }

    /// Exact stationary OU samples at half-aperture spacing, with a quadratic
    /// interpolation of the ECEF velocity between samples. The derivative and
    /// integral of this polynomial provide a consistent physical IMU and GNSS
    /// trajectory. The interpolation approximates between-node Brownian motion.
    pub fn advance(&mut self, scenario: Scenario, start: f64, dt: f64) -> [RigidBodySample; 3] {
        let mut nodes = [
            trajectory(scenario, start),
            trajectory(scenario, start + 0.5 * dt),
            trajectory(scenario, start + dt),
        ];
        let s0 = self.residual;
        let sm = self.advance_residual(0.5 * dt);
        let s1 = self.advance_residual(0.5 * dt);
        let [v0, vm, v1] = core::array::from_fn(|i| Self::velocity(&nodes[i], [s0, sm, s1][i]));
        let p0 = self.displacement_e;
        let pm = p0 + (v0 * 5. + vm * 8. - v1) * (dt / 24.);
        let p1 = p0 + (v0 + vm * 4. + v1) * (dt / 6.);
        let acceleration = [
            (-v0 * 3. + vm * 4. - v1) / dt,
            (v1 - v0) / dt,
            (v0 - vm * 4. + v1 * 3.) / dt,
        ];
        for (i, node) in nodes.iter_mut().enumerate() {
            node.reference.position_ecef_m =
                (Vector::from_array(node.reference.position_ecef_m) + [p0, pm, p1][i]).into_array();
            node.reference.velocity_ecef_mps =
                (Vector::from_array(node.reference.velocity_ecef_mps) + [v0, vm, v1][i])
                    .into_array();
            node.reference.acceleration_ecef_mps2 =
                (Vector::from_array(node.reference.acceleration_ecef_mps2) + acceleration[i])
                    .into_array();
        }
        self.displacement_e = p1;
        nodes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_samples_and_one_second_transition_match_specification() {
        let mut squares = [0.; 2];
        let mut crosses = [0.; 2];
        let mut end_squares = [0.; 2];
        let runs = 4096;
        for seed in 0..runs {
            let mut truth = ColoredNhcTruth::new(seed);
            let initial = truth.residual;
            let end = truth.advance_residual(1.);
            for i in 0..2 {
                squares[i] += initial[i] * initial[i];
                crosses[i] += initial[i] * end[i];
                end_squares[i] += end[i] * end[i];
            }
        }
        for axis in 0..2 {
            let expected_var = TRUTH_STD_MPS[axis].powi(2);
            let expected_corr = (-1. / TRUTH_CORRELATION_S[axis]).exp();
            assert!((squares[axis] / runs as f64 / expected_var - 1.).abs() < 0.08);
            assert!((end_squares[axis] / runs as f64 / expected_var - 1.).abs() < 0.08);
            assert!(
                (crosses[axis] / (squares[axis] * end_squares[axis]).sqrt() - expected_corr).abs()
                    < 0.025
            );
        }
    }
}

//! Shared noise-source columns for one physical IMU aperture.
//! Prediction and observations refer to the same prior, IMU and latent drives.

use crate::navigation::config::FilterConfig;
use crate::navigation::estimation::ObservationBlock;
use crate::navigation::geodetic::{EARTH_RATE, Ecef};
use crate::navigation::measurement::Model;
use crate::navigation::prediction::Prediction;
use crate::navigation::state::{ERROR_DIM, ErrorIndex as E, IMU_INPUT_DIM, NominalState};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use stack_algebra::Float as _;
use stack_algebra::robotics::Vector3;
use stack_algebra::{Factor, MapMut, Matrix, Vector};

// First columns multiply the prior errors, then the interval-mean IMU noise.
// Quadrature sources begin at the same column in all physical blocks.
pub(super) const LATENT_SOURCE_START: usize = ERROR_DIM + IMU_INPUT_DIM;

/// Immutable source maps, shared by every physical measurement of one aperture.
pub(super) struct ApertureSources<'a> {
    pub(super) white: &'a Matrix<6, 6>,
    pub(super) mean_scale: f32,
    pub(super) pseudo_valid_duration_s: [f32; 2],
    pub(super) latent: &'a LatentQuadrature,
    pub(super) rear_column: usize,
    pub(super) turn_column: usize,
    pub(super) receiver_column: usize,
}

impl ApertureSources<'_> {
    pub(super) fn fill_block<const C: usize, const M: usize, const N: usize>(
        &self,
        block: &mut ObservationBlock<C, M>,
        model: &Model<N>,
        first: usize,
        local_h: &Matrix<N, 21>,
        epoch: f32,
        integrated: bool,
    ) {
        for row in 0..block.rows {
            let axis = first + row;
            let h = model.h.block::<1, 21>(axis, 0).expect("observation axis");
            let d = model.d.block::<1, 6>(axis, 0).expect("observation axis");
            let destination = block.factor.row_mut(row);
            for (column, value) in destination[..ERROR_DIM].iter_mut().enumerate() {
                *value = h[(0, column)];
            }
            self.white.upper_triangular().premul_into(
                &d,
                &mut MapMut::<1, 6, _>::from_slice(
                    &mut destination[ERROR_DIM..LATENT_SOURCE_START],
                )
                .expect("IMU columns fit"),
            );
            for value in &mut destination[ERROR_DIM..LATENT_SOURCE_START] {
                *value *= self.mean_scale;
            }
        }
        self.latent
            .fill_block(block, first, local_h, epoch, integrated);
    }
}

pub(super) fn add_block_noise<const C: usize, const M: usize, const K: usize>(
    block: &mut ObservationBlock<C, M>,
    noise: &Matrix<K, K>,
    first: usize,
    column: usize,
    scale: f32,
) {
    for row in 0..block.rows {
        for c in 0..K {
            block.factor[row][column + c] = noise[(first + row, c)] * scale;
        }
    }
}

pub(super) fn scale_sample_noise<const C: usize>(error: &mut Factor<21, C>, scale: f32) {
    for row in error.rows_mut().take(E::ACCEL_CORRECTION) {
        for value in &mut row[ERROR_DIM..LATENT_SOURCE_START] {
            *value *= scale;
        }
    }
}

/// Nonzero coefficients of G, AG and A²G for one driving-noise source.
/// Store these once, then construct only the currently needed source vector.
#[derive(Clone, Copy)]
struct DrivingResponse {
    bias_clock: Vector<7>,
    acceleration: Vector3<Ecef>,
    angular_rate: Vector3<Ecef>,
    acceleration_rate: Vector3<Ecef>,
    angular_rate_rate: Vector3<Ecef>,
}

impl DrivingResponse {
    const ZERO: Self = Self {
        bias_clock: Vector::from_columns([[0.0; 7]]),
        acceleration: Vector3::from_array([0.0; 3]),
        angular_rate: Vector3::from_array([0.0; 3]),
        acceleration_rate: Vector3::from_array([0.0; 3]),
        angular_rate_rate: Vector3::from_array([0.0; 3]),
    };

    fn project<const N: usize>(
        &self,
        h: &Matrix<N, 21>,
        row: usize,
        include_quadratic: bool,
    ) -> [f32; 3] {
        // Only the nonzero blocks of G, AG and A²G can contribute.
        let mut constant = h[(row, E::DELAY)] * self.bias_clock[6];
        let mut linear = 0.;
        let mut quadratic = 0.;
        for axis in 0..3 {
            let velocity = h[(row, E::VELOCITY + axis)];
            let attitude = h[(row, E::ATTITUDE + axis)];
            constant += h[(row, E::ACCEL_CORRECTION + axis)] * self.bias_clock[axis]
                + h[(row, E::GYRO_CORRECTION + axis)] * self.bias_clock[3 + axis];
            linear += velocity * self.acceleration[axis] + attitude * self.angular_rate[axis];
            if include_quadratic {
                quadratic += h[(row, axis)] * self.acceleration[axis]
                    + velocity * self.acceleration_rate[axis]
                    + attitude * self.angular_rate_rate[axis];
            }
        }
        [constant, linear, quadratic]
    }
}

/// Positive second-order frozen-system quadrature, split at the receiver epoch.
/// The source order is invariant across prediction and every observation.
pub(super) struct LatentQuadrature {
    responses: [DrivingResponse; 7],
    source_count: usize,
    nodes: [(f32, f32); 4],
    node_count: usize,
}

impl LatentQuadrature {
    pub(super) fn new(
        prediction: &Prediction,
        midpoint: &NominalState,
        config: &FilterConfig,
        gnss_epoch_offset: Option<f32>,
    ) -> Self {
        let intensity = config.noise.bias_clock.factor();
        let mut result = Self {
            responses: [DrivingResponse::ZERO; 7],
            source_count: 0,
            nodes: [(0.0, 0.0); 4],
            node_count: 0,
        };
        let force = midpoint
            .q_es
            .rotate(prediction.input.specific_force + midpoint.b_f);
        for c in 0..7 {
            if intensity[(c, c)] == 0.0 {
                continue;
            }
            let acceleration = midpoint.q_es.rotate(Vector3::from_array([
                intensity[(0, c)],
                intensity[(1, c)],
                intensity[(2, c)],
            ]));
            let angular_rate = midpoint.q_es.rotate(Vector3::from_array([
                intensity[(3, c)],
                intensity[(4, c)],
                intensity[(5, c)],
            ]));
            let coriolis = EARTH_RATE.cross(&acceleration);
            let attitude_acceleration = force.cross(&angular_rate);
            let earth_rotation = EARTH_RATE.cross(&angular_rate);
            result.responses[result.source_count] = DrivingResponse {
                bias_clock: Vector::from_fn(|row, _| intensity[(row, c)]),
                acceleration,
                angular_rate,
                acceleration_rate: Vector3::from_array(core::array::from_fn(|row| {
                    -2.0 * coriolis[row] - attitude_acceleration[row]
                })),
                angular_rate_rate: -earth_rotation,
            };
            result.source_count += 1;
        }
        if result.source_count != 0 {
            let split = gnss_epoch_offset.unwrap_or(prediction.dt);
            for (lo, hi) in [(0.0, split), (split, prediction.dt)] {
                if hi <= lo {
                    continue;
                }
                let scale = ((hi - lo) * 0.5).sqrt();
                for node in [0.211_324_87_f32, 0.788_675_1_f32] {
                    result.nodes[result.node_count] = (lo + node * (hi - lo), scale);
                    result.node_count += 1;
                }
            }
        }
        result
    }

    pub(super) fn columns(&self) -> usize {
        self.source_count * self.node_count
    }

    pub(super) fn fill_error<const C: usize>(&self, dt: f32, error: &mut Factor<21, C>) {
        for (source, response) in self.responses[..self.source_count].iter().enumerate() {
            for (node, &(impulse, scale)) in self.nodes[..self.node_count].iter().enumerate() {
                let remaining = dt - impulse;
                let quadratic = 0.5 * remaining * remaining;
                let column = LATENT_SOURCE_START + node * self.source_count + source;
                for axis in 0..3 {
                    error[(axis, column)] = scale * (quadratic * response.acceleration[axis]);
                    error[(E::VELOCITY + axis, column)] = scale
                        * (remaining * response.acceleration[axis]
                            + quadratic * response.acceleration_rate[axis]);
                    error[(E::ATTITUDE + axis, column)] = scale
                        * (remaining * response.angular_rate[axis]
                            + quadratic * response.angular_rate_rate[axis]);
                    error[(E::ACCEL_CORRECTION + axis, column)] = scale * response.bias_clock[axis];
                    error[(E::GYRO_CORRECTION + axis, column)] =
                        scale * response.bias_clock[3 + axis];
                }
                error[(E::DELAY, column)] = scale * response.bias_clock[6];
            }
        }
    }

    fn fill_block<const C: usize, const M: usize, const N: usize>(
        &self,
        block: &mut ObservationBlock<C, M>,
        first: usize,
        h: &Matrix<N, 21>,
        epoch: f32,
        integrated: bool,
    ) {
        // GNSS sees only nodes before its capture epoch. A vehicle
        // constraint integrates the response up to the aperture end.
        let mut weights = [([0.; 3], 0.); 4];
        let mut nodes = 0;
        for &(impulse, scale) in &self.nodes[..self.node_count] {
            if impulse > epoch {
                break;
            }
            let span = epoch - impulse;
            let half_span_squared = 0.5 * span * span;
            let coefficients = if integrated {
                [span, half_span_squared, 0.]
            } else {
                [1., span, half_span_squared]
            };
            weights[nodes] = (coefficients, scale);
            nodes += 1;
        }
        if nodes == 0 {
            return;
        }

        for (source, response) in self.responses[..self.source_count].iter().enumerate() {
            for row in 0..block.rows {
                let [constant, linear, quadratic] = response.project(h, first + row, !integrated);
                let destination = block.factor.row_mut(row);
                for (node, &([w0, w1, w2], scale)) in weights[..nodes].iter().enumerate() {
                    let column = LATENT_SOURCE_START + node * self.source_count + source;
                    destination[column] = scale * (w0 * constant + w1 * linear + w2 * quadratic);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::navigation::state::ErrorState;

    #[test]
    fn latent_observation_projection_matches_dense_response() {
        fn basis(response: &DrivingResponse) -> (ErrorState, ErrorState, ErrorState) {
            let mut b = ErrorState::zeros();
            let mut ab = ErrorState::zeros();
            let mut aab = ErrorState::zeros();
            for row in 0..3 {
                b[9 + row] = response.bias_clock[row];
                b[12 + row] = response.bias_clock[3 + row];
                ab[3 + row] = response.acceleration[row];
                ab[6 + row] = response.angular_rate[row];
                aab[row] = response.acceleration[row];
                aab[3 + row] = response.acceleration_rate[row];
                aab[6 + row] = response.angular_rate_rate[row];
            }
            b[18] = response.bias_clock[6];
            (b, ab, aab)
        }

        let mut latent = LatentQuadrature {
            responses: [DrivingResponse::ZERO; 7],
            source_count: 1,
            nodes: [(0.001, 0.08), (0.004, 0.03), (0.007, 0.045), (0.009, 0.028)],
            node_count: 4,
        };
        latent.responses[0] = DrivingResponse {
            bias_clock: Vector::from_array([0.2, -0.1, 0.3, -0.4, 0.5, 0.6, 0.7]),
            acceleration: Vector3::new(0.1, -0.5, 0.2),
            angular_rate: Vector3::new(-0.3, 0.4, 0.8),
            acceleration_rate: Vector3::new(0.4, 0.2, -0.6),
            angular_rate_rate: Vector3::new(0.3, -0.2, 0.9),
        };
        let h = Matrix::<4, 21>::from_fn(|r, c| ((r * 7 + c * 3) % 19) as f32 * 0.13 - 1.);
        let (b, ab, aab) = basis(&latent.responses[0]);
        for (epoch, integrated) in [(0., false), (0.008, false), (0.01, true)] {
            let mut block = ObservationBlock::<31, 2>::zero(2);
            latent.fill_block(&mut block, 1, &h, epoch, integrated);
            for (node, &(impulse, scale)) in latent.nodes.iter().enumerate() {
                for row in 0..2 {
                    let expected = if impulse > epoch {
                        0.
                    } else {
                        let span = epoch - impulse;
                        let direction = if integrated {
                            b * span + ab * (0.5 * span * span)
                        } else {
                            b + ab * span + aab * (0.5 * span * span)
                        };
                        scale * (h.block::<1, 21>(1 + row, 0).unwrap() * direction)[0]
                    };
                    assert!((block.factor[(row, 27 + node)] - expected).abs() < 2e-8);
                }
            }
        }
    }
}

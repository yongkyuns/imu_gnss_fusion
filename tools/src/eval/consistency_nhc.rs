//! Diagnostic, causal per-axis NHC covariance hypothesis. No truth or constraint
//! innovation enters the policy. The correlation times and motion scales are
//! engineering assumptions for this sensitivity study, not measured vehicle data.
use sensor_fusion::navigation::geodetic::EARTH_RATE;
use sensor_fusion::navigation::prediction::{ImuInput, gravity};
use sensor_fusion::navigation::{NominalState, SpectralDensity};
use serde::Serialize;
use stack_algebra::Matrix;

// Persistent tire slip, body/path pitch mismatch, and short suspension motion
// have different correlation times. Use Q = 2 tau sigma_v², the integrated
// covariance of an exponentially correlated residual, as a white approximation.
const LATERAL_ANGLE_STD_RAD: f32 = 2.0 * std::f32::consts::PI / 180.0;
const VERTICAL_ANGLE_STD_RAD: f32 = std::f32::consts::PI / 180.0;
const EFFECTIVE_POINT_STD_M: f32 = 0.5;
pub(super) const DEFAULT_PERSISTENT_CORRELATION_S: [f64; 2] = [10.0, 5.0];
const HEAVE_CORRELATION_S: f32 = 0.5;
const HEAVE_VELOCITY_TIME_S: f32 = 0.2;
const SMOOTHING_TIME_S: f32 = 0.5;

pub(super) struct AdaptiveNhc {
    excess_intensity: [f32; 2],
    persistent_correlation_s: [f32; 2],
}

impl AdaptiveNhc {
    pub fn new(state: &NominalState, persistent_correlation_s: [f32; 2]) -> Self {
        Self {
            excess_intensity: Self::motion_intensity(
                persistent_correlation_s,
                state.v_e.norm(),
                0.,
                0.,
                0.,
            ),
            persistent_correlation_s,
        }
    }

    fn motion_intensity(
        persistent_correlation_s: [f32; 2],
        speed: f32,
        yaw_rate: f32,
        pitch_rate: f32,
        vertical_accel: f32,
    ) -> [f32; 2] {
        [
            2. * persistent_correlation_s[0]
                * ((speed * LATERAL_ANGLE_STD_RAD).powi(2)
                    + (yaw_rate * EFFECTIVE_POINT_STD_M).powi(2)),
            2. * persistent_correlation_s[1]
                * ((speed * VERTICAL_ANGLE_STD_RAD).powi(2)
                    + (pitch_rate * EFFECTIVE_POINT_STD_M).powi(2))
                + 2. * HEAVE_CORRELATION_S * (vertical_accel * HEAVE_VELOCITY_TIME_S).powi(2),
        ]
    }

    /// Consume one completed aperture's measured motion for the *next* weight.
    pub fn observe(&mut self, state: &NominalState, input: ImuInput, dt: f32) {
        let c_ce = state.car_attitude().inverse();
        let velocity_c = c_ce * state.v_e;
        let rate_c =
            state.q_cs * (input.angular_rate + state.b_omega - state.q_es.inverse() * EARTH_RATE);
        let acceleration_e = state.q_es * (input.specific_force + state.b_f) + gravity(state.x_e).0
            - EARTH_RATE.cross(&state.v_e) * 2.;
        let acceleration_c = c_ce * acceleration_e;
        let risk = Self::motion_intensity(
            self.persistent_correlation_s,
            velocity_c.x.hypot(velocity_c.y),
            rate_c.z,
            rate_c.y,
            acceleration_c.z,
        );
        let blend = 1. - (-dt / SMOOTHING_TIME_S).exp();
        for (estimate, target) in self.excess_intensity.iter_mut().zip(risk) {
            *estimate += blend * (target - *estimate);
        }
    }

    pub fn intensity(&self, baseline: SpectralDensity<2>, adaptive: [bool; 2]) -> Matrix<2, 2> {
        let mut intensity = baseline.intensity();
        for (axis, enabled) in adaptive.into_iter().enumerate() {
            if enabled {
                intensity[(axis, axis)] += self.excess_intensity[axis];
            }
        }
        intensity
    }
}

/// Per-opportunity independent sigmas; covariance of shared IMU noise and
/// state uncertainty are handled separately in production conditioning.
#[derive(Clone, Debug, Serialize)]
pub struct NhcWeightSummary {
    pub opportunities: usize,
    pub min_sigma_mps: [f64; 2],
    pub rms_sigma_mps: [f64; 2],
    pub max_sigma_mps: [f64; 2],
}

#[derive(Default)]
pub(super) struct NhcWeightAccumulator {
    count: usize,
    min: [f64; 2],
    sum_squared: [f64; 2],
    max: [f64; 2],
}

impl NhcWeightAccumulator {
    pub fn observe(&mut self, intensity: Matrix<2, 2>, represented_duration: f32) {
        for axis in 0..2 {
            let variance = f64::from(intensity[(axis, axis)] / represented_duration);
            let sigma = variance.sqrt();
            self.min[axis] = if self.count == 0 {
                sigma
            } else {
                self.min[axis].min(sigma)
            };
            self.max[axis] = self.max[axis].max(sigma);
            self.sum_squared[axis] += variance;
        }
        self.count += 1;
    }

    pub fn summarize(&self) -> Option<NhcWeightSummary> {
        (self.count != 0).then(|| NhcWeightSummary {
            opportunities: self.count,
            min_sigma_mps: self.min,
            rms_sigma_mps: self.sum_squared.map(|sum| (sum / self.count as f64).sqrt()),
            max_sigma_mps: self.max,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stack_algebra::Vector;

    #[test]
    fn lateral_and_vertical_motion_add_independent_intensities() {
        let times = [10., 5.];
        let rolling = AdaptiveNhc::motion_intensity(times, 5., 0., 0., 0.);
        let turn = AdaptiveNhc::motion_intensity(times, 5., 0.3, 0., 0.);
        let heave = AdaptiveNhc::motion_intensity(times, 5., 0., 0., 1.);
        assert!(turn[0] > rolling[0]);
        assert_eq!(turn[1], rolling[1]);
        assert_eq!(heave[0], rolling[0]);
        assert!(heave[1] > rolling[1]);
        let policy = AdaptiveNhc {
            excess_intensity: heave,
            persistent_correlation_s: times,
        };
        let baseline = SpectralDensity::diagonal(Vector::from_array([0.05; 2])).unwrap();
        let y = policy.intensity(baseline, [true, false]);
        let z = policy.intensity(baseline, [false, true]);
        let both = policy.intensity(baseline, [true, true]);
        assert_eq!(y[(1, 1)], baseline.intensity()[(1, 1)]);
        assert_eq!(z[(0, 0)], baseline.intensity()[(0, 0)]);
        assert_eq!(both[(0, 0)], y[(0, 0)]);
        assert_eq!(both[(1, 1)], z[(1, 1)]);
    }
}

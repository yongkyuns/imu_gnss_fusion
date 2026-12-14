//! Initial alignment from gravity and a matched change in velocity.
//!
//! The quiet IMU window is consumed once. A bounded preintegration then relates
//! the measured specific-force integral to two receiver velocities. No heading
//! is inferred at rest, and no local rotation update is asked to recover an
//! upside-down installation. The first motion must have the configured travel
//! direction and negligible lateral velocity at the rear axle. Antenna and axle
//! geometry enter both the coupled mean and its covariance. Vehicle bank and
//! pitch remain uncertain startup priors, not recurring zero-angle observations.

mod geometry;

use super::InitializationError;
use crate::navigation::covariance::Udu;
use crate::navigation::geodetic::{
    Car, EARTH_RATE, Ecef, Mat3, Ned, Sensor, ecef_to_geodetic, ned_to_ecef,
};
use crate::navigation::prediction::{ImuInput, Prediction, gravity};
use crate::navigation::{GnssObservation, ImuInterval, NominalState, VelocityProjection};
use crate::{Config, InitialTravelDirection, MountMode};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)] // Tests or unified dependencies can also link std.
use stack_algebra::Float as _;
use stack_algebra::robotics::{
    Rotation, Vector3, left_jacobian, skew, triad_rotation, triad_rotation_direction,
};
use stack_algebra::{Factor, Matrix, Vector};

// Alignment error coordinates (not additional navigation-filter states):
//  0..3   relative attitude;          3..6   specific-force integral
//  6..9   accelerometer correction;  9..12  gyro correction
// 12..15  quiet corrected-force error; 15    current clock
// 16      baseline clock;            17..20 baseline relative attitude
// 20..23  baseline angular rate;     23     original clock
const N: usize = 24;
// Independent compressed sources plus the six noise sources of the current IMU aperture.
const C: usize = N + 6;
// Output factor: alignment, two GNSS fixes, mounting/vehicle tilt, geometry,
// unobserved vertical velocity, original fix, and remainder driving noise.
const OUT: usize = C + 6 + 6 + 3 + 2 + 2 + 6 + 7;

/// Identity dynamics with four nonzero coupling blocks. Frozen coordinates
/// retain their original values and correlations.
struct MotionTransition {
    gyro_to_rotation: Mat3,
    rotation_to_integral: Mat3,
    force_to_integral: Mat3,
    gyro_to_integral: Mat3,
}

impl MotionTransition {
    fn apply(&self, direction: Vector<N>) -> Vector<N> {
        let mut result = direction;
        for r in 0..3 {
            for k in 0..3 {
                result[r] += self.gyro_to_rotation[(r, k)] * direction[9 + k];
                result[3 + r] += self.rotation_to_integral[(r, k)] * direction[k]
                    + self.force_to_integral[(r, k)] * direction[6 + k]
                    + self.gyro_to_integral[(r, k)] * direction[9 + k];
            }
        }
        result
    }
}

/// Bounded startup preintegration and uncertainty, before the navigation filter exists.
/// The first GNSS velocity and a stationary gravity vector define the alignment
/// experiment; `finish` produces no prior until yaw is sufficiently observable.
/// All operations must use the same immutable configuration as construction.
/// The owning facade supplies it by reference instead of storing another copy.
#[derive(Clone, Debug)]
pub struct MotionAlignment {
    first: GnssObservation,
    origin: GnssObservation,
    origin_s: f64,
    rebased: bool,
    start_s: f64,
    epoch_s: f64,
    quiet_force: Vector3<Sensor>,
    gyro_correction: Vector3<Sensor>,
    relative: Rotation<Sensor, Sensor>,
    base_relative: Rotation<Sensor, Sensor>,
    base_gyro_sensitivity: Mat3,
    base_input: ImuInput,
    integral: Vector3<Sensor>,
    gyro_sensitivity: Matrix<6, 3>,
    factor: Factor<N, C>,
    last_input: ImuInput,
    last_aperture_s: f32,
}

impl MotionAlignment {
    pub fn new(
        first: GnssObservation,
        quiet_force: Vector3<Sensor>,
        quiet_gyro: Vector3<Sensor>,
        quiet_duration_s: f32,
        config: &Config,
    ) -> Result<Self, InitializationError> {
        if first.velocity_projection.dimensions() < 2
            || !first.stamp_s.is_finite()
            || !first.position_e.is_finite()
            || !first.velocity_e.is_finite()
            || !quiet_duration_s.is_finite()
            || quiet_duration_s <= 0.
            || !quiet_force.is_finite()
            || !quiet_gyro.is_finite()
            || !quiet_force.dot(&quiet_force).is_finite()
            || quiet_force.dot(&quiet_force) == 0.
        {
            return Err(InitializationError::InvalidObservation);
        }
        let mut factor = Factor::<N, C>::zero();
        let quiet = config.filter.noise.imu.factor();
        let mean_scale = 1. / quiet_duration_s.sqrt();
        for r in 0..3 {
            factor[6 + r][6 + r] = config.initialization.prior_std[9 + r];
            factor[12 + r][6 + r] = config.initialization.prior_std[9 + r];
            factor[12 + r][10 + r] = config.initialization.gravity_residual_std_mps2;
            for k in 0..6 {
                if config.filter.calibration.gyro_correction {
                    factor[9 + r][k] = -quiet[(3 + r, k)] * mean_scale;
                }
                factor[12 + r][k] = quiet[(r, k)] * mean_scale;
            }
            if !config.filter.calibration.gyro_correction {
                factor[9 + r][13 + r] = config.initialization.prior_std[12 + r];
            }
        }
        factor[15][9] = config.initialization.prior_std[18];
        factor[16][9] = config.initialization.prior_std[18];
        factor[23][9] = config.initialization.prior_std[18];
        let start_s = first.stamp_s - f64::from(config.initialization.delay_s);
        Ok(Self {
            first,
            origin: first,
            origin_s: start_s,
            rebased: false,
            start_s,
            epoch_s: start_s,
            quiet_force,
            gyro_correction: if config.filter.calibration.gyro_correction {
                -quiet_gyro
            } else {
                Vector3::default()
            },
            relative: Rotation::identity(),
            base_relative: Rotation::identity(),
            base_gyro_sensitivity: Mat3::zeros(),
            base_input: ImuInput {
                specific_force: quiet_force,
                angular_rate: quiet_gyro,
            },
            integral: Vector3::default(),
            gyro_sensitivity: Matrix::zeros(),
            factor,
            last_input: ImuInput {
                specific_force: quiet_force,
                angular_rate: quiet_gyro,
            },
            last_aperture_s: quiet_duration_s,
        })
    }

    pub fn start_s(&self) -> f64 {
        self.start_s
    }
    pub fn epoch_s(&self) -> f64 {
        self.epoch_s
    }

    /// Advance one physical input mean. If the last aperture is trimmed at a
    /// receiver epoch, its original duration still determines Q/T. The final
    /// six factor columns retain that same mean's noise for `finish`.
    pub fn propagate(
        &mut self,
        interval: ImuInterval,
        measured_aperture_s: f32,
        config: &Config,
    ) -> Result<(), InitializationError> {
        self.advance(interval, measured_aperture_s, false, config)
    }

    fn advance(
        &mut self,
        interval: ImuInterval,
        measured_aperture_s: f32,
        reuse_last_input: bool,
        config: &Config,
    ) -> Result<(), InitializationError> {
        let dt = (interval.end_s - interval.start_s) as f32;
        if interval.start_s != self.epoch_s
            || !dt.is_finite()
            || dt <= 0.
            || !measured_aperture_s.is_finite()
            || measured_aperture_s < dt
            || dt > config.filter.max_interval_s
            || !interval.input.is_finite()
        {
            return Err(InitializationError::InvalidObservation);
        }
        let r0 = self.relative.matrix();
        let angle = (interval.input.angular_rate + self.gyro_correction) * dt;
        let increment = Rotation::<Sensor, Sensor>::from_rotation_vector(angle)
            .ok_or(InitializationError::InvalidObservation)?;
        let relative = self.relative * increment;
        let r1 = relative.matrix();
        let force0 = r0 * interval.input.specific_force.as_vector();
        let force1 = r1 * interval.input.specific_force.as_vector();
        let gamma = (r0 * left_jacobian(angle.as_vector())) * dt;
        let va = skew(&(force0 + force1)) * (-0.5 * dt);
        let vf = (r0 + r1) * (0.5 * dt);
        let vg = (skew(&force1) * gamma) * (-0.5 * dt);
        let transition = MotionTransition {
            gyro_to_rotation: gamma,
            rotation_to_integral: va,
            force_to_integral: vf,
            gyro_to_integral: vg,
        };
        // Completed aperture noise joins the independent sources. Reused
        // aperture columns remain separate to preserve their correlation.
        let prior_columns = if reuse_last_input { N } else { C };
        let mut sources = Factor::<N, { C + 7 }>::zero();
        for k in 0..prior_columns {
            let column = transition.apply(Vector::from_fn(|r, _| self.factor[r][k]));
            for r in 0..N {
                sources[r][k] = column[r];
            }
        }
        let latent = config.filter.noise.bias_clock.factor();
        let latent_rows = [6, 7, 8, 9, 10, 11, 15];
        let latent_scale = 0.5 * dt.sqrt();
        for k in 0..7 {
            let mut injection = Vector::zeros();
            for (j, r) in latent_rows.into_iter().enumerate() {
                injection[r] = latent[(j, k)];
            }
            let transported = transition.apply(injection);
            for r in 0..N {
                sources[r][prior_columns + k] = latent_scale * (injection[r] + transported[r]);
            }
        }
        sources.compress_columns_in_place()?;
        let white = config.filter.noise.imu.factor();
        let scale = 1. / measured_aperture_s.sqrt();
        // Compression is the last fallible operation. Commit the independent
        // sources and then update one aperture-noise column at a time in place.
        // A split aperture must read its old column before overwriting it.
        for r in 0..N {
            self.factor[r][..N].copy_from_slice(&sources[r][..N]);
        }
        for k in 0..6 {
            let mut aperture = Vector::<N>::zeros();
            for r in 0..3 {
                for j in 0..3 {
                    aperture[r] += gamma[(r, j)] * white[(3 + j, k)];
                    aperture[3 + r] +=
                        vf[(r, j)] * white[(j, k)] + vg[(r, j)] * white[(3 + j, k)];
                }
                aperture[r] *= scale;
                aperture[3 + r] *= scale;
            }
            if reuse_last_input {
                let previous = transition.apply(Vector::from_fn(|r, _| self.factor[r][N + k]));
                aperture += previous;
            }
            for r in 0..N {
                self.factor[r][N + k] = aperture[r];
            }
        }
        let old_angle = self.gyro_sensitivity.block_at::<3, 3, 0, 0>().to_matrix();
        let old_force = self.gyro_sensitivity.block_at::<3, 3, 3, 0>().to_matrix();
        self.gyro_sensitivity
            .block_mut_at::<3, 3, 0, 0>()
            .copy_from(&(old_angle + gamma));
        self.gyro_sensitivity
            .block_mut_at::<3, 3, 3, 0>()
            .copy_from(&(old_force + vg + va * old_angle));
        self.integral += Vector3::from_vector((force0 + force1) * (0.5 * dt));
        self.relative = relative;
        self.epoch_s = interval.end_s;
        self.last_input = interval.input;
        self.last_aperture_s = measured_aperture_s;
        Ok(())
    }

    /// Restart the matched velocity span without another gravity likelihood.
    /// The original quiet frame and its uncertainty remain; only the discarded
    /// integral is reset. Frozen baseline kinematics retain their correlations.
    pub fn rebase(
        &mut self,
        first: GnssObservation,
        remainder_end_s: f64,
        config: &Config,
    ) -> Result<(), InitializationError> {
        if first.stamp_s - f64::from(config.initialization.delay_s) != self.epoch_s
            || first.velocity_projection.dimensions() < 2
            || !remainder_end_s.is_finite()
            || remainder_end_s < self.epoch_s
        {
            return Err(InitializationError::InvalidObservation);
        }
        let white = config.filter.noise.imu.factor();
        let scale = 1. / self.last_aperture_s.sqrt();
        for column in 0..C {
            for r in 0..3 {
                self.factor[17 + r][column] = self.factor[r][column];
                self.factor[20 + r][column] = self.factor[9 + r][column]
                    + if column >= N {
                        white[(3 + r, column - N)] * scale
                    } else {
                        0.
                    };
                self.factor[3 + r][column] = 0.;
            }
            self.factor[16][column] = self.factor[15][column];
        }
        self.base_relative = self.relative;
        self.base_gyro_sensitivity = self.gyro_sensitivity.block_at::<3, 3, 0, 0>().to_matrix();
        self.base_input = self.last_input;
        self.integral = Vector3::default();
        self.gyro_sensitivity
            .block_mut_at::<3, 3, 3, 0>()
            .copy_from(&Mat3::zeros());
        self.first = first;
        self.start_s = self.epoch_s;
        self.rebased = true;
        if remainder_end_s > self.epoch_s {
            self.advance(
                ImuInterval {
                    start_s: self.epoch_s,
                    end_s: remainder_end_s,
                    input: self.last_input,
                },
                self.last_aperture_s,
                true,
                config,
            )?;
        }
        Ok(())
    }

    /// Construct one joint prior, then consume the remainder of the last input
    /// aperture with the SAME six physical noise columns. A failed information
    /// check leaves the preintegrator unchanged.
    pub fn finish(
        &self,
        last: GnssObservation,
        max_yaw_sigma_rad: f32,
        remainder_end_s: f64,
        config: &Config,
    ) -> Result<Option<(NominalState, Udu<21>)>, InitializationError> {
        let time = (self.epoch_s - self.start_s) as f32;
        if time <= 0.
            || time > config.initialization.motion_window_max_s
            || last.velocity_projection.dimensions() < 2
            || last.velocity_e.dot(&last.velocity_e) == 0.
        {
            return Ok(None);
        }
        let epoch = last.stamp_s - f64::from(config.initialization.delay_s);
        if epoch != self.epoch_s
            || !remainder_end_s.is_finite()
            || remainder_end_s < epoch
            || !max_yaw_sigma_rad.is_finite()
            || max_yaw_sigma_rad <= 0.
        {
            return Err(InitializationError::InvalidObservation);
        }
        let geometry = geometry::AlignmentGeometry::new(self, last, config)?;
        let estimate = geometry.solve_alignment();
        let Some(candidate) = estimate.as_ref().map_err(|error| *error)? else {
            return Ok(None);
        };
        // Implicit differentiation of the converged attitude/course equations.
        let Some(inverse) = geometry.fixed_point_inverse(candidate)? else {
            return Ok(None);
        };
        let first_factor = receiver_factor(self.first);
        let last_factor = receiver_factor(last);
        let origin_factor = receiver_factor(self.origin);
        let white = config.filter.noise.imu.factor();
        let mean_scale = 1. / self.last_aperture_s.sqrt();
        let mut factor = Factor::<21, OUT>::zero();
        let mut yaw_variance = 0.0_f32;
        let mut course_variance = 0.0_f32;
        let up_norm = candidate.up.dot(&candidate.up).sqrt();
        if !up_norm.is_finite() || up_norm <= 0. {
            return Err(InitializationError::InvalidObservation);
        }
        let up = candidate.up / up_norm;
        for column in 0..OUT - 7 {
            let z = Vector::<N>::from_fn(|r, _| {
                if column < C {
                    self.factor[r][column]
                } else {
                    0.
                }
            });
            let mut source = geometry::NoiseDirection {
                relative: Vector3::from_vector(*z.segment_at::<3, 0>()),
                base_relative: Vector3::from_vector(*z.segment_at::<3, 17>()),
                integral: Vector3::from_vector(*z.segment_at::<3, 3>()),
                quiet_force: Vector3::from_vector(*z.segment_at::<3, 12>()),
                gyro: Vector3::from_vector(*z.segment_at::<3, 9>()),
                base_gyro: Vector3::from_vector(*z.segment_at::<3, 20>()),
                ..geometry::NoiseDirection::default()
            };
            for r in 0..3 {
                if (C..C + 6).contains(&column) {
                    source.p0[r] = first_factor[(r, column - C)];
                    source.v0[r] = first_factor[(3 + r, column - C)];
                }
                if (C + 6..C + 12).contains(&column) {
                    source.p1[r] = last_factor[(r, column - C - 6)];
                    source.v1[r] = last_factor[(3 + r, column - C - 6)];
                }
                source.p0[r] += self.first.velocity_e[r] * z[16];
                source.p1[r] += last.velocity_e[r] * z[15];
                source.v0[r] += candidate.antenna_acceleration0[r] * z[16];
                source.v1[r] += candidate.antenna_acceleration1[r] * z[15];
                if (N..C).contains(&column) {
                    source.gyro[r] += white[(3 + r, column - N)] * mean_scale;
                }
                if self.rebased {
                    if (C + 19..C + 25).contains(&column) {
                        source.origin_position[r] = origin_factor[(r, column - C - 19)];
                    }
                    source.origin_position[r] += self.origin.velocity_e[r] * z[23];
                } else {
                    source.origin_position[r] = source.p0[r];
                }
            }
            if column == C + 17 && self.first.velocity_projection.dimensions() == 2 {
                source.v0 += local_down(self.first)? * config.initialization.prior_std[5];
            }
            if column == C + 18 && last.velocity_projection.dimensions() == 2 {
                source.v1 += local_down(last)? * config.initialization.prior_std[5];
            }
            match config.initialization.mount_mode {
                MountMode::Auto => {
                    for r in 0..2 {
                        if column == C + 12 + r {
                            source.car_tilt_n[r] = config.initialization.prior_std[6 + r];
                        }
                    }
                }
                MountMode::Manual(_) => {
                    for r in 0..3 {
                        if column == C + 12 + r {
                            source.mount[r] = config.initialization.prior_std[15 + r];
                        }
                    }
                }
            }
            if column == C + 15 {
                source.height = config.initialization.prior_std[19];
            }
            if column == C + 16 {
                source.rear = config.initialization.prior_std[20];
            }
            let free = geometry
                .differentiate(candidate, Vector::zeros(), &source)?
                .fixed_point;
            let parameters = inverse * free;
            let output = geometry.differentiate(candidate, parameters, &source)?;
            for r in 0..3 {
                factor[r][column] = output.position[r];
                factor[3 + r][column] = output.velocity[r];
                factor[6 + r][column] = output.attitude[r];
                factor[9 + r][column] = z[6 + r];
                factor[12 + r][column] = z[9 + r] + output.earth_bias[r];
                factor[15 + r][column] = output.mounting[r];
            }
            factor[18][column] = z[15];
            factor[19][column] = source.height;
            factor[20][column] = source.rear;
            let yaw = up.as_vector().dot(parameters.segment_at::<3, 0>());
            yaw_variance += yaw * yaw;
            course_variance += parameters.w * parameters.w;
        }
        if !yaw_variance.is_finite()
            || !course_variance.is_finite()
            || yaw_variance.sqrt() > max_yaw_sigma_rad
            || (matches!(config.initialization.mount_mode, MountMode::Auto)
                && course_variance.sqrt() > max_yaw_sigma_rad)
        {
            return Ok(None);
        }
        let mut state = candidate.state;
        let remainder = (remainder_end_s - epoch) as f32;
        if remainder > 0. {
            let prediction = Prediction::new(&state, self.last_input, remainder);
            let prediction = prediction.as_ref().map_err(|error| *error)?;
            // One source vector is sufficient; only the first nine coordinates
            // have dynamics, so unchanged rows retain their amplitudes exactly.
            for column in 0..OUT - 7 {
                let original = Vector::<21>::from_fn(|r, _| factor[r][column]);
                let mut transported = prediction.propagate_error(&original);
                if (N..C).contains(&column) {
                    let input = Vector::<6>::from_fn(|k, _| white[(k, column - N)]);
                    transported += prediction.propagate_input(&input) * mean_scale;
                }
                for r in 0..9 {
                    factor[r][column] = transported[r];
                }
            }
            // sqrt(dt) (B + dt/2 A B), using the two nonzero rotation blocks.
            let rotation = prediction.state_at(0.5 * remainder)?.q_es.matrix();
            let driving = config.filter.noise.bias_clock.factor();
            let amplitude = remainder.sqrt();
            for source in 0..7 {
                let column = OUT - 7 + source;
                for r in 0..3 {
                    factor[3 + r][column] = amplitude
                        * (0..3)
                            .map(|j| 0.5 * remainder * rotation[(r, j)] * driving[(j, source)])
                            .sum::<f32>();
                    factor[6 + r][column] = amplitude
                        * (0..3)
                            .map(|j| 0.5 * remainder * rotation[(r, j)] * driving[(3 + j, source)])
                            .sum::<f32>();
                }
                for r in 0..6 {
                    factor[9 + r][column] = amplitude * driving[(r, source)];
                }
                factor[18][column] = amplitude * driving[(6, source)];
            }
            state = prediction.end;
        }
        let mut prior = (state, Udu::zero());
        Udu::factor_into(&mut factor, OUT, &mut prior.1)?;
        Ok(Some(prior))
    }
}

fn receiver_factor(g: GnssObservation) -> Matrix<6, 6> {
    let raw = g.covariance.factor();
    let mut factor = raw;
    if !matches!(g.velocity_projection, VelocityProjection::Ecef) {
        g.velocity_projection.matrix().T().mul_into(
            &raw.block_at::<3, 6, 3, 0>(),
            &mut factor.block_mut_at::<3, 6, 3, 0>(),
        );
    }
    factor
}

fn local_down(g: GnssObservation) -> Result<Vector3<Ecef>, InitializationError> {
    let lla = ecef_to_geodetic(g.position_e).ok_or(InitializationError::InvalidObservation)?;
    Ok(
        ned_to_ecef(lla[0], lla[1]).ok_or(InitializationError::InvalidObservation)?
            * Vector3::<Ned>::new(0., 0., 1.),
    )
}

#[cfg(test)]
mod tests;

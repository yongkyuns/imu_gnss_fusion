//! Global coarse alignment from gravity and a matched change in velocity.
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
use crate::navigation::covariance::{NumericalError, Udu};
use crate::navigation::math::*;
use crate::navigation::prediction::{
    ImuInput, Prediction, continuous_transition, gravity, latent_injection,
};
use crate::navigation::{GnssObservation, ImuInterval, NominalState, VelocityProjection};
use crate::{Config, InitialTravelDirection, MountMode};

// [relative attitude, force integral, accelerometer correction, gyro correction,
//  quiet corrected-force error, current clock, baseline clock,
//  baseline relative attitude, baseline corrected angular rate, origin clock]. Temporary
// coordinates, not additional navigation-filter states.
const N: usize = 24;
const C: usize = N + 6;
const OUT: usize = C + 6 + 6 + 3 + 2 + 2 + 6 + 7;

#[derive(Clone, Debug)]
pub struct MotionAlignment {
    config: Config,
    first: GnssObservation,
    origin: GnssObservation,
    origin_s: f64,
    rebased: bool,
    start_s: f64,
    epoch_s: f64,
    quiet_force: [f32; 3],
    gyro_correction: [f32; 3],
    relative: Rotation<Sensor, Sensor>,
    base_relative: Rotation<Sensor, Sensor>,
    base_gyro_sensitivity: Mat3,
    base_input: ImuInput,
    integral: [f32; 3],
    gyro_sensitivity: [[f32; 3]; 6],
    factor: [[f32; C]; N],
    last_input: ImuInput,
    last_aperture_s: f32,
}

impl MotionAlignment {
    pub fn new(
        first: GnssObservation,
        quiet_force: [f32; 3],
        quiet_gyro: [f32; 3],
        quiet_duration_s: f32,
        config: Config,
    ) -> Result<Self, InitializationError> {
        if first.velocity_projection.dimensions() < 2
            || !first.stamp_s.is_finite()
            || !first.position_e.iter().all(|x| x.is_finite())
            || !first.velocity_e.iter().all(|x| x.is_finite())
            || !quiet_duration_s.is_finite()
            || quiet_duration_s <= 0.
            || !quiet_force.iter().chain(&quiet_gyro).all(|x| x.is_finite())
            || unit(quiet_force).is_none()
        {
            return Err(InitializationError::InvalidObservation);
        }
        let mut factor = [[0.; C]; N];
        let quiet = config.filter.noise.imu.factor();
        let mean_scale = 1. / libm::sqrtf(quiet_duration_s);
        for r in 0..3 {
            factor[6 + r][6 + r] = config.initialization.prior_std[9 + r];
            factor[12 + r][6 + r] = config.initialization.prior_std[9 + r];
            factor[12 + r][10 + r] = config.initialization.gravity_residual_std_mps2;
            for k in 0..6 {
                if config.filter.calibration.gyro_correction {
                    factor[9 + r][k] = -quiet[3 + r][k] * mean_scale;
                }
                factor[12 + r][k] = quiet[r][k] * mean_scale;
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
            config,
            first,
            origin: first,
            origin_s: start_s,
            rebased: false,
            start_s,
            epoch_s: start_s,
            quiet_force,
            gyro_correction: if config.filter.calibration.gyro_correction {
                quiet_gyro.map(|v| -v)
            } else {
                [0.; 3]
            },
            relative: Rotation::identity(),
            base_relative: Rotation::identity(),
            base_gyro_sensitivity: [[0.; 3]; 3],
            base_input: ImuInput {
                specific_force: quiet_force,
                angular_rate: quiet_gyro,
            },
            integral: [0.; 3],
            gyro_sensitivity: [[0.; 3]; 6],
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
    ) -> Result<(), InitializationError> {
        self.advance(interval, measured_aperture_s, false)
    }

    fn advance(
        &mut self,
        interval: ImuInterval,
        measured_aperture_s: f32,
        reuse_last_input: bool,
    ) -> Result<(), InitializationError> {
        let dt = (interval.end_s - interval.start_s) as f32;
        if interval.start_s != self.epoch_s
            || !dt.is_finite()
            || dt <= 0.
            || !measured_aperture_s.is_finite()
            || measured_aperture_s < dt
            || dt > self.config.filter.max_interval_s
            || !interval.input.is_finite()
        {
            return Err(InitializationError::InvalidObservation);
        }
        let r0 = self.relative.matrix();
        let angle = add(interval.input.angular_rate, self.gyro_correction).map(|v| v * dt);
        let increment = Rotation::<Sensor, Sensor>::new(rotation_vector_quaternion(angle))
            .ok_or(InitializationError::InvalidObservation)?;
        let relative = self.relative.compose(&increment);
        let r1 = relative.matrix();
        let force0 = mat_vec(r0, interval.input.specific_force);
        let force1 = mat_vec(r1, interval.input.specific_force);
        let gamma = scale(mat_mul(r0, left_jacobian(angle)), dt);
        let va = scale(skew(add(force0, force1)), -0.5 * dt);
        let vf = scale(mat_add(r0, r1), 0.5 * dt);
        let vg = scale(mat_mul(skew(force1), gamma), -0.5 * dt);
        let mut transition: [[f32; N]; N] =
            core::array::from_fn(|r| core::array::from_fn(|k| if r == k { 1. } else { 0. }));
        let mut input = [[0.; 6]; N];
        for r in 0..3 {
            for k in 0..3 {
                transition[r][9 + k] = gamma[r][k];
                transition[3 + r][k] = va[r][k];
                transition[3 + r][6 + k] = vf[r][k];
                transition[3 + r][9 + k] = vg[r][k];
                input[r][3 + k] = gamma[r][k];
                input[3 + r][k] = vf[r][k];
                input[3 + r][3 + k] = vg[r][k];
            }
        }
        let prior = if reuse_last_input {
            core::array::from_fn(|r| core::array::from_fn(|k| self.factor[r][k]))
        } else {
            let mut previous = self.factor;
            compress_factor(&mut previous)?
        };
        // Independent bias/clock increments use positive midpoint quadrature.
        let latent = self.config.filter.noise.bias_clock.factor();
        let mut sources = [[0.; N + 7]; N];
        let latent_rows = [6, 7, 8, 9, 10, 11, 15];
        for r in 0..N {
            for k in 0..N {
                sources[r][k] = (0..N).map(|j| transition[r][j] * prior[j][k]).sum();
            }
            for k in 0..7 {
                sources[r][N + k] = libm::sqrtf(dt)
                    * (0..7)
                        .map(|j| {
                            let index = latent_rows[j];
                            0.5 * (transition[r][index] + if r == index { 1. } else { 0. })
                                * latent[j][k]
                        })
                        .sum::<f32>();
            }
        }
        let independent = compress_factor(&mut sources)?;
        let white = self.config.filter.noise.imu.factor();
        let scale = 1. / libm::sqrtf(measured_aperture_s);
        let mut factor = [[0.; C]; N];
        for r in 0..N {
            factor[r][..N].copy_from_slice(&independent[r]);
            for k in 0..6 {
                factor[r][N + k] = (0..6).map(|j| input[r][j] * white[j][k]).sum::<f32>() * scale;
                if reuse_last_input {
                    factor[r][N + k] += (0..N)
                        .map(|j| transition[r][j] * self.factor[j][N + k])
                        .sum::<f32>();
                }
            }
        }
        let old = self.gyro_sensitivity;
        for r in 0..3 {
            for k in 0..3 {
                self.gyro_sensitivity[r][k] = old[r][k] + gamma[r][k];
                self.gyro_sensitivity[3 + r][k] =
                    old[3 + r][k] + vg[r][k] + (0..3).map(|j| va[r][j] * old[j][k]).sum::<f32>();
            }
        }
        self.integral = add(self.integral, add(force0, force1).map(|v| 0.5 * dt * v));
        self.relative = relative;
        self.factor = factor;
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
    ) -> Result<(), InitializationError> {
        if first.stamp_s - f64::from(self.config.initialization.delay_s) != self.epoch_s
            || first.velocity_projection.dimensions() < 2
            || !remainder_end_s.is_finite()
            || remainder_end_s < self.epoch_s
        {
            return Err(InitializationError::InvalidObservation);
        }
        let white = self.config.filter.noise.imu.factor();
        let scale = 1. / libm::sqrtf(self.last_aperture_s);
        for column in 0..C {
            for r in 0..3 {
                self.factor[17 + r][column] = self.factor[r][column];
                self.factor[20 + r][column] = self.factor[9 + r][column]
                    + if column >= N {
                        white[3 + r][column - N] * scale
                    } else {
                        0.
                    };
                self.factor[3 + r][column] = 0.;
            }
            self.factor[16][column] = self.factor[15][column];
        }
        self.base_relative = self.relative;
        self.base_gyro_sensitivity = core::array::from_fn(|r| self.gyro_sensitivity[r]);
        self.base_input = self.last_input;
        self.integral = [0.; 3];
        self.gyro_sensitivity[3..6].fill([0.; 3]);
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
    ) -> Result<Option<(NominalState, Udu<21>)>, InitializationError> {
        let time = (self.epoch_s - self.start_s) as f32;
        if time <= 0.
            || time > self.config.initialization.motion_window_max_s
            || last.velocity_projection.dimensions() < 2
            || dot(last.velocity_e, last.velocity_e) == 0.
        {
            return Ok(None);
        }
        let epoch = last.stamp_s - f64::from(self.config.initialization.delay_s);
        if epoch != self.epoch_s
            || !remainder_end_s.is_finite()
            || remainder_end_s < epoch
            || !max_yaw_sigma_rad.is_finite()
            || max_yaw_sigma_rad <= 0.
        {
            return Err(InitializationError::InvalidObservation);
        }
        let problem = geometry::Problem::new(self, last)?;
        let Some(candidate) = problem.solve()? else {
            return Ok(None);
        };
        let Some(inverse) = problem.inverse_jacobian(&candidate)? else {
            return Ok(None);
        };
        let first_factor = receiver_factor(self.first);
        let last_factor = receiver_factor(last);
        let origin_factor = receiver_factor(self.origin);
        let white = self.config.filter.noise.imu.factor();
        let mean_scale = 1. / libm::sqrtf(self.last_aperture_s);
        let mut factor = [[0.; OUT]; 21];
        let mut yaw_variance = 0.0_f32;
        let mut course_variance = 0.0_f32;
        let up = unit(candidate.up).ok_or(InitializationError::InvalidObservation)?;
        for column in 0..OUT - 7 {
            let z: [f32; N] = core::array::from_fn(|r| {
                if column < C {
                    self.factor[r][column]
                } else {
                    0.
                }
            });
            let mut source = geometry::Source {
                relative: [z[0], z[1], z[2]],
                base_relative: [z[17], z[18], z[19]],
                integral: [z[3], z[4], z[5]],
                quiet_force: [z[12], z[13], z[14]],
                gyro: [z[9], z[10], z[11]],
                base_gyro: [z[20], z[21], z[22]],
                ..geometry::Source::default()
            };
            for r in 0..3 {
                if (C..C + 6).contains(&column) {
                    source.p0[r] = first_factor[r][column - C];
                    source.v0[r] = first_factor[3 + r][column - C];
                }
                if (C + 6..C + 12).contains(&column) {
                    source.p1[r] = last_factor[r][column - C - 6];
                    source.v1[r] = last_factor[3 + r][column - C - 6];
                }
                source.p0[r] += self.first.velocity_e[r] * z[16];
                source.p1[r] += last.velocity_e[r] * z[15];
                source.v0[r] += candidate.antenna_acceleration0[r] * z[16];
                source.v1[r] += candidate.antenna_acceleration1[r] * z[15];
                if (N..C).contains(&column) {
                    source.gyro[r] += white[3 + r][column - N] * mean_scale;
                }
                if self.rebased {
                    if (C + 19..C + 25).contains(&column) {
                        source.origin_position[r] = origin_factor[r][column - C - 19];
                    }
                    source.origin_position[r] += self.origin.velocity_e[r] * z[23];
                } else {
                    source.origin_position[r] = source.p0[r];
                }
            }
            if column == C + 17 && self.first.velocity_projection.dimensions() == 2 {
                source.v0 = add(
                    source.v0,
                    local_down(self.first)?.map(|v| v * self.config.initialization.prior_std[5]),
                );
            }
            if column == C + 18 && last.velocity_projection.dimensions() == 2 {
                source.v1 = add(
                    source.v1,
                    local_down(last)?.map(|v| v * self.config.initialization.prior_std[5]),
                );
            }
            match self.config.initialization.mount_mode {
                MountMode::Auto => {
                    for r in 0..2 {
                        if column == C + 12 + r {
                            source.car_tilt_n[r] = self.config.initialization.prior_std[6 + r];
                        }
                    }
                }
                MountMode::Manual(_) => {
                    for r in 0..3 {
                        if column == C + 12 + r {
                            source.mount[r] = self.config.initialization.prior_std[15 + r];
                        }
                    }
                }
            }
            if column == C + 15 {
                source.height = self.config.initialization.prior_std[19];
            }
            if column == C + 16 {
                source.rear = self.config.initialization.prior_std[20];
            }
            let free = problem.direction(&candidate, [0.; 4], &source)?.fixed_point;
            let parameters: [f32; 4] =
                core::array::from_fn(|r| (0..4).map(|k| inverse[r][k] * free[k]).sum());
            let output = problem.direction(&candidate, parameters, &source)?;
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
            let yaw = dot(up, [parameters[0], parameters[1], parameters[2]]);
            yaw_variance += yaw * yaw;
            course_variance += parameters[3] * parameters[3];
        }
        if !yaw_variance.is_finite()
            || !course_variance.is_finite()
            || libm::sqrtf(yaw_variance) > max_yaw_sigma_rad
            || (matches!(self.config.initialization.mount_mode, MountMode::Auto)
                && libm::sqrtf(course_variance) > max_yaw_sigma_rad)
        {
            return Ok(None);
        }
        let mut state = candidate.state;
        let remainder = (remainder_end_s - epoch) as f32;
        if remainder > 0. {
            let prediction = Prediction::new(&state, self.last_input, remainder)?;
            let original = factor;
            for r in 0..21 {
                for column in 0..OUT - 7 {
                    factor[r][column] = (0..21)
                        .map(|k| prediction.transition[r][k] * original[k][column])
                        .sum();
                    if (N..C).contains(&column) {
                        factor[r][column] += (0..6)
                            .map(|k| prediction.input_jacobian[r][k] * white[k][column - N])
                            .sum::<f32>()
                            * mean_scale;
                    }
                }
            }
            let a = continuous_transition(&prediction.state_at(0.5 * remainder)?, self.last_input);
            let injection = latent_injection();
            let driving = self.config.filter.noise.bias_clock.factor();
            for r in 0..21 {
                for column in 0..7 {
                    factor[r][OUT - 7 + column] = libm::sqrtf(remainder)
                        * (0..7)
                            .map(|j| {
                                let transported = injection[r][j]
                                    + 0.5
                                        * remainder
                                        * (0..21).map(|k| a[r][k] * injection[k][j]).sum::<f32>();
                                transported * driving[j][column]
                            })
                            .sum::<f32>();
                }
            }
            state = prediction.end;
        }
        let prior = Udu::from_factor_in_place(&mut factor, OUT)?;
        Ok(Some((state, prior)))
    }
}

/// Compress independent source columns by right orthogonal rotations.
///
/// Frozen and current kinematics can be exactly dependent immediately after a
/// rebase. Keep their square-root amplitudes directly: an orthogonal residual
/// can be representable in f32 even when its squared UDU pivot is not. Givens
/// rotations preserve the joint covariance without a rank threshold or added
/// uncertainty. Columns still shared with a boundary remainder are kept
/// outside this compression.
fn compress_factor<const K: usize>(
    rows: &mut [[f32; K]; N],
) -> Result<[[f32; N]; N], NumericalError> {
    if K < N {
        return Err(NumericalError::InvalidDimension);
    }
    if rows.iter().flatten().any(|v| !v.is_finite()) {
        return Err(NumericalError::NonFinite);
    }
    for i in 0..N {
        for k in (i + 1..K).rev() {
            let a = rows[i][i];
            let b = rows[i][k];
            if b == 0. {
                continue;
            }
            let norm = libm::hypotf(a, b);
            if !norm.is_finite() {
                return Err(NumericalError::NonFinite);
            }
            let cosine = a / norm;
            let sine = b / norm;
            for row in rows.iter_mut().skip(i + 1) {
                let x = row[i];
                let y = row[k];
                row[i] = cosine * x + sine * y;
                row[k] = cosine * y - sine * x;
            }
            rows[i][i] = norm;
            rows[i][k] = 0.;
        }
    }
    let reduced: [[f32; N]; N] = core::array::from_fn(|r| core::array::from_fn(|c| rows[r][c]));
    if reduced.iter().flatten().any(|v| !v.is_finite()) {
        return Err(NumericalError::NonFinite);
    }
    Ok(reduced)
}

fn unit(v: [f32; 3]) -> Option<[f32; 3]> {
    let n = libm::sqrtf(dot(v, v));
    (n.is_finite() && n > 0.).then(|| v.map(|x| x / n))
}
fn unit_direction(v: [f32; 3], dv: [f32; 3]) -> Result<[f32; 3], InitializationError> {
    let u = unit(v).ok_or(InitializationError::InvalidObservation)?;
    let n = libm::sqrtf(dot(v, v));
    Ok(sub(dv, u.map(|x| x * dot(u, dv))).map(|x| x / n))
}
fn basis(up: [f32; 3], acceleration: [f32; 3]) -> Option<Mat3> {
    let z = unit(up)?;
    // Two cross products keep the small horizontal direction orthogonal when
    // the much larger gravity integral is nearly parallel to `z`.
    let x = unit(cross(cross(z, acceleration), z))?;
    let y = cross(z, x);
    Some(transpose([x, y, z]))
}
fn basis_direction(
    up: [f32; 3],
    acceleration: [f32; 3],
    du: [f32; 3],
    da: [f32; 3],
) -> Result<Mat3, InitializationError> {
    let z = unit(up).ok_or(InitializationError::InvalidObservation)?;
    let dz = unit_direction(up, du)?;
    let transverse = cross(z, acceleration);
    let dtransverse = add(cross(dz, acceleration), cross(z, da));
    let h = cross(transverse, z);
    let dh = add(cross(dtransverse, z), cross(transverse, dz));
    let x = unit(h).ok_or(InitializationError::InvalidObservation)?;
    let dx = unit_direction(h, dh)?;
    let dy = add(cross(dz, x), cross(z, dx));
    Ok(transpose([dx, dy, dz]))
}
fn triad(f: [f32; 3], a: [f32; 3], up: [f32; 3], b: [f32; 3]) -> Option<Mat3> {
    Some(mat_mul(basis(up, b)?, transpose(basis(f, a)?)))
}
#[allow(clippy::too_many_arguments)]
fn triad_direction(
    f: [f32; 3],
    a: [f32; 3],
    up: [f32; 3],
    b: [f32; 3],
    df: [f32; 3],
    da: [f32; 3],
    du: [f32; 3],
    db: [f32; 3],
) -> Result<[f32; 3], InitializationError> {
    let s = basis(f, a).ok_or(InitializationError::InvalidObservation)?;
    let e = basis(up, b).ok_or(InitializationError::InvalidObservation)?;
    let ds = basis_direction(f, a, df, da)?;
    let de = basis_direction(up, b, du, db)?;
    let r = mat_mul(e, transpose(s));
    let dr = mat_add(mat_mul(de, transpose(s)), mat_mul(e, transpose(ds)));
    let tangent = mat_mul(dr, transpose(r));
    Ok([
        0.5 * (tangent[2][1] - tangent[1][2]),
        0.5 * (tangent[0][2] - tangent[2][0]),
        0.5 * (tangent[1][0] - tangent[0][1]),
    ])
}
fn receiver_factor(g: GnssObservation) -> [[f32; 6]; 6] {
    let raw = g.covariance.factor();
    let mut factor = raw;
    let projection = g.velocity_projection.matrix();
    if !matches!(g.velocity_projection, VelocityProjection::Ecef) {
        for r in 0..3 {
            for k in 0..6 {
                factor[3 + r][k] = (0..g.velocity_projection.dimensions())
                    .map(|j| projection[j][r] * raw[3 + j][k])
                    .sum();
            }
        }
    }
    factor
}
fn local_down(g: GnssObservation) -> Result<[f32; 3], InitializationError> {
    let lla = ecef_to_geodetic(Position::new(g.position_e))
        .ok_or(InitializationError::InvalidObservation)?;
    Ok(ned_to_ecef(lla[0], lla[1])
        .ok_or(InitializationError::InvalidObservation)?
        .rotate(Vector3::new([0., 0., 1.]))
        .components)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::navigation::MeasurementCovariance;

    #[test]
    fn orthogonal_compression_preserves_dependent_and_tiny_sources() {
        // Many correlated coordinates driven by only seven physical sources,
        // including exact copies as occur when freezing a rebase baseline.
        let mut rows = [[0.; N + 7]; N];
        for (r, row) in rows.iter_mut().enumerate() {
            for k in 0..7 {
                row[N + k] = ((r * 3 + k * 5) % 11) as f32 * 0.003;
            }
        }
        rows[16] = rows[23];
        rows[17] = rows[0];
        rows[18] = rows[1];
        rows[19] = rows[2];
        let original = rows;
        let reduced = compress_factor(&mut rows).unwrap();
        for r in 0..N {
            for c in 0..N {
                let expected = (0..N + 7)
                    .map(|k| f64::from(original[r][k]) * f64::from(original[c][k]))
                    .sum::<f64>();
                let actual = (0..N)
                    .map(|k| f64::from(reduced[r][k]) * f64::from(reduced[c][k]))
                    .sum::<f64>();
                assert!((actual - expected).abs() <= 2e-6 * expected.abs());
            }
        }

        // A genuinely independent amplitude whose square underflows in f32
        // is still represented, rather than mistaken for a fixed direction.
        let mut tiny = [[0.; N + 7]; N];
        for (r, row) in tiny.iter_mut().enumerate().take(N - 1) {
            row[r] = 0.01;
        }
        tiny[N - 1][N + 6] = 2e-25;
        let reduced = compress_factor(&mut tiny).unwrap();
        assert_eq!(reduced[N - 1][N - 1], 2e-25);
        assert_eq!(reduced[N - 1][N - 1] * reduced[N - 1][N - 1], 0.);

        // A finite input can overflow in an already completed factor column;
        // later pivot norms alone cannot detect this unsupported magnitude.
        let mut overflow = [[0.; N + 7]; N];
        overflow[0][0] = 1.;
        overflow[0][1] = 1.;
        overflow[1][0] = f32::MAX;
        overflow[1][1] = f32::MAX;
        assert_eq!(
            compress_factor(&mut overflow),
            Err(NumericalError::NonFinite)
        );
    }

    struct StraightMotion {
        position: [f64; 3],
        q_en: Rotation<Ecef, Ned>,
        q_es: Rotation<Ecef, Sensor>,
        q_cs: Rotation<Car, Sensor>,
        acceleration: [f32; 3],
        correction: [f32; 3],
    }
    impl StraightMotion {
        fn new() -> Self {
            let position = geodetic_to_ecef(0.7, -1.4, 100.).unwrap().components;
            let q_en = ned_to_ecef(0.7, -1.4).unwrap();
            let q_nc =
                Rotation::<Ned, Car>::new(rotation_vector_quaternion([0., 0., -2.3])).unwrap();
            let q_cs = Rotation::new(quaternion_product(
                rotation_vector_quaternion([0., 0., 1.5]),
                quaternion_product(
                    rotation_vector_quaternion([0., 0.04, 0.]),
                    rotation_vector_quaternion([3.11, 0., 0.]),
                ),
            ))
            .unwrap();
            let q_ec = q_en.compose(&q_nc);
            Self {
                position,
                q_en,
                q_es: q_ec.compose(&q_cs),
                q_cs,
                acceleration: q_ec.rotate(Vector3::new([2., 0., 0.])).components,
                correction: [0.001, -0.011, 0.005],
            }
        }
        fn quiet(&self) -> ImuInput {
            let (g, _) = gravity(self.position);
            ImuInput {
                specific_force: self
                    .q_es
                    .inverse()
                    .rotate(Vector3::new(g.map(|v| -v)))
                    .components,
                angular_rate: sub(
                    self.q_es
                        .inverse()
                        .rotate(Vector3::new(EARTH_RATE))
                        .components,
                    self.correction,
                ),
            }
        }
        fn input(&self, time: f32) -> ImuInput {
            let v = self.acceleration.map(|v| v * time);
            let position = core::array::from_fn(|r| {
                self.position[r] + f64::from(0.5 * self.acceleration[r] * time * time)
            });
            let (g, _) = gravity(position);
            ImuInput {
                specific_force: self
                    .q_es
                    .inverse()
                    .rotate(Vector3::new(add(
                        sub(self.acceleration, g),
                        cross(EARTH_RATE, v).map(|v| 2. * v),
                    )))
                    .components,
                angular_rate: self.quiet().angular_rate,
            }
        }
        fn receiver(&self, time: f32) -> GnssObservation {
            GnssObservation {
                stamp_s: 10. + f64::from(time),
                position_e: core::array::from_fn(|r| {
                    self.position[r] + f64::from(0.5 * self.acceleration[r] * time * time)
                }),
                velocity_e: self.acceleration.map(|v| v * time),
                velocity_projection: VelocityProjection::Ecef,
                covariance: MeasurementCovariance::diagonal([1., 1., 1., 0.0004, 0.0004, 0.0004])
                    .unwrap(),
            }
        }
        fn alignment(&self, config: Config) -> MotionAlignment {
            let quiet = self.quiet();
            MotionAlignment::new(
                self.receiver(0.),
                quiet.specific_force,
                quiet.angular_rate,
                1.,
                config,
            )
            .unwrap()
        }
    }
    fn integrate(motion: &StraightMotion, alignment: &mut MotionAlignment, end: f64) {
        while alignment.epoch_s() < end {
            let start_s = alignment.epoch_s();
            let end_s = (start_s + 0.01).min(end);
            alignment
                .propagate(
                    ImuInterval {
                        start_s,
                        end_s,
                        input: motion.input(((start_s + end_s) * 0.5 - 10.) as f32),
                    },
                    (end_s - start_s) as f32,
                )
                .unwrap();
        }
    }

    #[test]
    fn upside_down_unknown_yaw_starts_from_gravity_and_acceleration() {
        let motion = StraightMotion::new();
        let mut alignment = motion.alignment(Config::default());
        integrate(&motion, &mut alignment, 12.);
        let (state, prior) = alignment
            .finish(motion.receiver(2.), 0.35, 12.)
            .unwrap()
            .unwrap();
        let error = mat_mul(state.q_cs.matrix(), transpose(motion.q_cs.matrix()));
        for r in 0..3 {
            for k in 0..3 {
                assert!((error[r][k] - IDENTITY3[r][k]).abs() < 0.001, "{error:?}");
            }
        }
        for r in 0..3 {
            assert!((state.b_omega.components[r] - motion.correction[r]).abs() < 1e-6);
            assert_eq!(state.b_f.components[r], 0.);
        }
        assert!(prior.variances().iter().all(|v| v.is_finite() && *v >= 0.));
    }

    #[test]
    fn end_velocity_noise_is_shared_by_yaw_velocity_and_mounting() {
        let motion = StraightMotion::new();
        let mut alignment = motion.alignment(Config::default());
        integrate(&motion, &mut alignment, 12.);
        let (state, prior) = alignment
            .finish(motion.receiver(2.), 0.35, 12.)
            .unwrap()
            .unwrap();
        let covariance = prior.to_covariance();
        let down = motion.q_en.rotate(Vector3::new([0., 0., 1.])).components;
        let lateral = state
            .car_attitude()
            .rotate(Vector3::new([0., 1., 0.]))
            .components;
        let sensor_yaw_velocity = (0..3)
            .map(|r| {
                (0..3)
                    .map(|k| down[r] * covariance[6 + r][3 + k] * lateral[k])
                    .sum::<f32>()
            })
            .sum::<f32>();
        let mount_yaw_velocity = (0..3)
            .map(|k| covariance[17][3 + k] * lateral[k])
            .sum::<f32>();
        // dpsi/dv_perpendicular = 1/|Delta v|, sharing the final v likelihood.
        assert!(
            (sensor_yaw_velocity - 0.0004 / 4.).abs() < 2e-6,
            "{sensor_yaw_velocity}"
        );
        // The same final-velocity angular error enters sensor yaw and course;
        // their difference cancels in mounting yaw for this straight motion.
        assert!(mount_yaw_velocity.abs() < 2e-6, "{mount_yaw_velocity}");
    }

    #[test]
    fn no_acceleration_does_not_invent_a_heading() {
        let motion = StraightMotion::new();
        let mut alignment = motion.alignment(Config::default());
        for _ in 0..200 {
            let start_s = alignment.epoch_s();
            alignment
                .propagate(
                    ImuInterval {
                        start_s,
                        end_s: start_s + 0.01,
                        input: motion.quiet(),
                    },
                    0.010001,
                )
                .unwrap();
        }
        let mut last = motion.receiver(0.);
        last.stamp_s = alignment.epoch_s();
        assert!(
            alignment
                .finish(last, 0.35, alignment.epoch_s())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn manual_mount_is_preserved_without_a_stationary_heading() {
        let motion = StraightMotion::new();
        let mut config = Config::default();
        config.initialization.mount_mode = MountMode::Manual(motion.q_cs.quaternion());
        let mut alignment = motion.alignment(config);
        integrate(&motion, &mut alignment, 12.);
        let (state, covariance) = alignment
            .finish(motion.receiver(2.), 0.35, 12.)
            .unwrap()
            .unwrap();
        assert_eq!(
            state.q_cs.quaternion(),
            Rotation::<Car, Sensor>::new(motion.q_cs.quaternion())
                .unwrap()
                .quaternion()
        );
        let variance = covariance.variances();
        for r in 0..3 {
            assert!(
                (variance[15 + r]
                    - config.initialization.prior_std[15 + r]
                        * config.initialization.prior_std[15 + r])
                    .abs()
                    < 1e-7
            );
        }
    }

    #[test]
    fn partial_boundary_and_remainder_share_the_same_gyro_mean() {
        let motion = StraightMotion::new();
        let mut config = Config::default();
        config.initialization.prior_std = [0.; 21];
        config.initialization.gravity_residual_std_mps2 = 0.;
        config.filter.noise.imu =
            crate::navigation::SpectralDensity::diagonal([0., 0., 0., 0.01, 0., 0.]).unwrap();
        config.filter.noise.bias_clock =
            crate::navigation::SpectralDensity::diagonal([0.; 7]).unwrap();
        let mut alignment = motion.alignment(config);
        integrate(&motion, &mut alignment, 12.);
        alignment.factor.fill([0.; C]);
        alignment.first.covariance = MeasurementCovariance::diagonal([0.; 6]).unwrap();
        let boundary = ImuInterval {
            start_s: 12.,
            end_s: 12.005,
            input: motion.input(2.005),
        };
        alignment.propagate(boundary, 0.01).unwrap();
        let mut receiver = motion.receiver(2.005);
        receiver.stamp_s = boundary.end_s;
        receiver.covariance = MeasurementCovariance::diagonal([0.; 6]).unwrap();
        let (_, covariance) = alignment.finish(receiver, 0.35, 12.01).unwrap().unwrap();
        let sensor_axis = motion.q_es.rotate(Vector3::new([1., 0., 0.])).components;
        let (g, _) = gravity(motion.position);
        let up = unit(g.map(|v| -v)).unwrap();
        let horizontal_axis = sub(sensor_axis, up.map(|v| v * dot(up, sensor_axis)));
        let h = unit(horizontal_axis).unwrap();
        let mut map = [[0.; 21]; 1];
        map[0][6..9].copy_from_slice(&h);
        let actual = covariance.projected_variances(&map).unwrap()[0];
        // Q/T * (h1+h2)^2, not Q/T*(h1^2+h2^2).
        let expected = 0.01 * 0.01 * dot(horizontal_axis, horizontal_axis);
        assert!((actual - expected).abs() < 2e-7, "{actual} != {expected}");
        assert!(actual > 1.9 * expected * 0.5);
    }

    #[test]
    fn future_driving_noise_does_not_change_earlier_gravity_or_clock() {
        let motion = StraightMotion::new();
        let mut config = Config::default();
        config.filter.noise.bias_clock = crate::navigation::SpectralDensity::diagonal([
            0.1, 0.2, 0.3, 0.0001, 0.0002, 0.0003, 0.05,
        ])
        .unwrap();
        let mut alignment = motion.alignment(config);
        let mut initial_factor = alignment.factor;
        let initial = Udu::from_factor_in_place(&mut initial_factor, C)
            .unwrap()
            .to_covariance();
        integrate(&motion, &mut alignment, 12.);
        let mut final_factor = alignment.factor;
        let final_covariance = Udu::from_factor_in_place(&mut final_factor, C)
            .unwrap()
            .to_covariance();
        for r in 0..3 {
            assert!((final_covariance[12 + r][12 + r] - initial[12 + r][12 + r]).abs() < 2e-6);
            assert!((final_covariance[6 + r][12 + r] - initial[6 + r][12 + r]).abs() < 2e-6);
            assert!(final_covariance[6 + r][6 + r] > initial[6 + r][6 + r] + 0.19);
        }
        assert!((final_covariance[16][16] - initial[16][16]).abs() < 1e-7);
        assert!((final_covariance[15][16] - initial[15][16]).abs() < 1e-7);
        assert!(final_covariance[15][15] > 0.099);
    }

    #[test]
    fn rebase_keeps_boundary_noise_and_its_baseline_correlation() {
        let truth = StraightMotion::new();
        let mut config = Config::default();
        config.initialization.prior_std = [0.; 21];
        config.initialization.gravity_residual_std_mps2 = 0.;
        config.filter.noise.imu =
            crate::navigation::SpectralDensity::diagonal([0., 0., 0., 0.01, 0., 0.]).unwrap();
        config.filter.noise.bias_clock =
            crate::navigation::SpectralDensity::diagonal([0.; 7]).unwrap();
        let mut alignment = truth.alignment(config);
        integrate(&truth, &mut alignment, 12.);
        alignment.factor.fill([0.; C]);
        alignment
            .propagate(
                ImuInterval {
                    start_s: 12.,
                    end_s: 12.005,
                    input: truth.input(2.005),
                },
                0.01,
            )
            .unwrap();
        let original_force = alignment.quiet_force;
        let mut first = truth.receiver(2.005);
        first.stamp_s = 12.005;
        alignment.rebase(first, 12.01).unwrap();
        assert_eq!(alignment.start_s(), 12.005);
        assert_eq!(alignment.epoch_s(), 12.01);
        assert_eq!(alignment.origin_s, 10.);
        assert_eq!(alignment.quiet_force, original_force);
        let mut factor = alignment.factor;
        let p = Udu::from_factor_in_place(&mut factor, C)
            .unwrap()
            .to_covariance();
        assert!((p[0][0] - 0.0001).abs() < 1e-8);
        assert!((p[17][17] - 0.000025).abs() < 1e-8);
        assert!((p[0][17] - 0.00005).abs() < 1e-8);
        assert!((p[20][20] - 1.).abs() < 1e-6);
        assert!((p[0][20] - 0.01).abs() < 1e-7);
    }

    #[test]
    fn rebase_retains_original_gravity_position_uncertainty() {
        let truth = StraightMotion::new();
        let mut config = Config::default();
        config.initialization.prior_std = [0.; 21];
        config.initialization.gravity_residual_std_mps2 = 0.;
        config.filter.noise.imu = crate::navigation::SpectralDensity::diagonal([0.; 6]).unwrap();
        config.filter.noise.bias_clock =
            crate::navigation::SpectralDensity::diagonal([0.; 7]).unwrap();
        let mut alignment = truth.alignment(config);
        alignment.origin.covariance =
            MeasurementCovariance::diagonal([1e6, 1e6, 1e6, 0., 0., 0.]).unwrap();
        alignment.first.covariance = alignment.origin.covariance;
        integrate(&truth, &mut alignment, 11.);
        let mut first = truth.receiver(1.);
        first.covariance = MeasurementCovariance::diagonal([0.; 6]).unwrap();
        alignment.rebase(first, 11.).unwrap();
        integrate(&truth, &mut alignment, 12.);
        let mut last = truth.receiver(2.);
        last.covariance = MeasurementCovariance::diagonal([0.; 6]).unwrap();
        let (_, prior) = alignment.finish(last, 0.35, 12.).unwrap().unwrap();
        let variance = prior.variances();
        assert!(variance[6..9].iter().sum::<f32>() > 1e-9);
        assert!(variance[..6].iter().all(|v| *v == 0.));
        alignment.origin.covariance = MeasurementCovariance::diagonal([0.; 6]).unwrap();
        let (_, exact) = alignment.finish(last, 0.35, 12.).unwrap().unwrap();
        assert!(exact.variances().iter().all(|v| *v == 0.));
    }

    #[test]
    fn full_angle_alignment_matches_independent_symbolic_references() {
        let csv =
            include_str!("../../../../tools/navigation_validation/motion_alignment_reference.csv");
        let mut input = [0.; 12];
        let mut expected_rotation = [[0.; 3]; 3];
        let mut cases = 0;
        for line in csv.lines().skip(1) {
            let mut fields = line.split(',');
            let case = fields.next().unwrap();
            let quantity = fields.next().unwrap();
            let rows: usize = fields.next().unwrap().parse().unwrap();
            let columns: usize = fields.next().unwrap().parse().unwrap();
            match quantity {
                "input" => {
                    assert_eq!((rows, columns), (1, 12));
                    for x in &mut input {
                        *x = fields.next().unwrap().parse().unwrap();
                    }
                }
                "rotation" => {
                    assert_eq!((rows, columns), (3, 3));
                    for x in expected_rotation.iter_mut().flatten() {
                        *x = fields.next().unwrap().parse().unwrap();
                    }
                }
                "jacobian" => {
                    assert_eq!((rows, columns), (3, 12));
                    let mut expected = [[0.; 12]; 3];
                    for x in expected.iter_mut().flatten() {
                        *x = fields.next().unwrap().parse::<f32>().unwrap();
                    }
                    let values: [[f32; 3]; 4] =
                        core::array::from_fn(|r| core::array::from_fn(|k| input[3 * r + k]));
                    let rotation = triad(values[0], values[1], values[2], values[3]).unwrap();
                    for r in 0..3 {
                        for k in 0..3 {
                            assert!(
                                (rotation[r][k] - expected_rotation[r][k]).abs() < 5e-6,
                                "case {case}, R[{r},{k}]"
                            );
                        }
                    }
                    for column in 0..12 {
                        let mut direction = [[0.; 3]; 4];
                        direction[column / 3][column % 3] = 1.;
                        let actual = triad_direction(
                            values[0],
                            values[1],
                            values[2],
                            values[3],
                            direction[0],
                            direction[1],
                            direction[2],
                            direction[3],
                        )
                        .unwrap();
                        for r in 0..3 {
                            assert!(
                                (actual[r] - expected[r][column]).abs()
                                    <= 5e-5 * (1. + expected[r][column].abs()),
                                "case {case}, H[{r},{column}]: {} != {}",
                                actual[r],
                                expected[r][column]
                            );
                        }
                    }
                    cases += 1;
                }
                _ => panic!("unknown quantity {quantity}"),
            }
            assert!(fields.next().is_none());
        }
        assert_eq!(cases, 8);
    }

    #[test]
    fn turning_start_resolves_nonzero_antenna_and_rear_axle_geometry() {
        let truth = StraightMotion::new();
        let mut config = Config::default();
        config.initialization.antenna_height_m = 1.7;
        config.initialization.rear_axle_distance_m = 2.2;
        config.filter.geometry.antenna_fixed_car = [0.6, 0.2, 0.];
        let antenna = [0.6, 0.2, -1.7];
        let rear = [-2.2, 0., 0.];
        // The rear point accelerates forward while yaw and roll rates change.
        // Roll is zero at both endpoints but its final rate is nonzero, so
        // antenna height contributes a real transverse antenna velocity.
        let kinematics = |t: f32| {
            let roll = 0.012 * t * t * (2. - t);
            let roll_rate = 0.012 * (4. * t - 3. * t * t);
            let roll_acceleration = 0.012 * (4. - 6. * t);
            let yaw_rate = 0.12 * t;
            let q_nc = Rotation::<Ned, Car>::new(quaternion_product(
                rotation_vector_quaternion([0., 0., -2.3 + 0.06 * t * t]),
                rotation_vector_quaternion([roll, 0., 0.]),
            ))
            .unwrap();
            let q_ec = truth.q_en.compose(&q_nc);
            let q_es = q_ec.compose(&truth.q_cs);
            let rate_c = [
                roll_rate,
                yaw_rate * libm::sinf(roll),
                yaw_rate * libm::cosf(roll),
            ];
            let rate_derivative = [
                roll_acceleration,
                0.12 * libm::sinf(roll) + yaw_rate * libm::cosf(roll) * roll_rate,
                0.12 * libm::cosf(roll) - yaw_rate * libm::sinf(roll) * roll_rate,
            ];
            let velocity_c = sub([2. * t, 0., 0.], cross(rate_c, rear));
            let acceleration_c = add(
                sub([2., 0., 0.], cross(rate_derivative, rear)),
                cross(rate_c, velocity_c),
            );
            (
                q_ec,
                q_es,
                q_ec.rotate(Vector3::new(velocity_c)).components,
                q_ec.rotate(Vector3::new(acceleration_c)).components,
                q_ec.rotate(Vector3::new(rate_c)).components,
            )
        };
        let (q_ec0, _, _, _, _) = kinematics(0.);
        let mut first = truth.receiver(0.);
        let initial_lever = q_ec0.rotate(Vector3::new(antenna)).components;
        for r in 0..3 {
            first.position_e[r] += f64::from(initial_lever[r]);
        }
        let quiet = truth.quiet();
        let mut alignment =
            MotionAlignment::new(first, quiet.specific_force, quiet.angular_rate, 1., config)
                .unwrap();
        let mut position = truth.position;
        let mut rebased: Option<MotionAlignment> = None;
        for step in 0..200 {
            let t0 = step as f32 * 0.01;
            let t1 = (step + 1) as f32 * 0.01;
            let (_, _, v0, _, _) = kinematics(t0);
            let (_, _, v1, _, _) = kinematics(t1);
            let (_, q_es, velocity, acceleration, rate) = kinematics(0.5 * (t0 + t1));
            let (g, _) = gravity(position);
            let input = ImuInput {
                specific_force: q_es
                    .inverse()
                    .rotate(Vector3::new(add(
                        sub(acceleration, g),
                        cross(EARTH_RATE, velocity).map(|v| 2. * v),
                    )))
                    .components,
                angular_rate: sub(
                    q_es.inverse()
                        .rotate(Vector3::new(add(rate, EARTH_RATE)))
                        .components,
                    truth.correction,
                ),
            };
            let start_s = alignment.epoch_s();
            let end_s = if step == 199 { 12. } else { start_s + 0.01 };
            if let Some(other) = rebased.as_mut() {
                other
                    .propagate(
                        ImuInterval {
                            start_s,
                            end_s,
                            input,
                        },
                        0.010001,
                    )
                    .unwrap();
            }
            alignment
                .propagate(
                    ImuInterval {
                        start_s,
                        end_s,
                        input,
                    },
                    0.010001,
                )
                .unwrap();
            for r in 0..3 {
                position[r] += f64::from(0.005 * (v0[r] + v1[r]));
            }
            if step == 99 {
                let (q_ec, _, velocity, _, rate) = kinematics(t1);
                let lever = q_ec.rotate(Vector3::new(antenna)).components;
                let mut fix = truth.receiver(t1);
                fix.stamp_s = end_s;
                fix.position_e = core::array::from_fn(|r| position[r] + f64::from(lever[r]));
                fix.velocity_e = add(velocity, cross(rate, lever));
                let mut other = alignment.clone();
                other.rebase(fix, end_s).unwrap();
                rebased = Some(other);
            }
        }
        let (q_ec, q_es, velocity, _, rate) = kinematics(2.);
        let lever = q_ec.rotate(Vector3::new(antenna)).components;
        let mut last = truth.receiver(2.);
        last.position_e = core::array::from_fn(|r| position[r] + f64::from(lever[r]));
        last.velocity_e = add(velocity, cross(rate, lever));
        for alignment in [&alignment, rebased.as_ref().unwrap()] {
            let (state, covariance) = alignment.finish(last, 0.35, 12.).unwrap().unwrap();
            let attitude_error = mat_mul(state.q_es.matrix(), transpose(q_es.matrix()));
            let mount_error = mat_mul(state.q_cs.matrix(), transpose(truth.q_cs.matrix()));
            for r in 0..3 {
                for k in 0..3 {
                    assert!(
                        (attitude_error[r][k] - IDENTITY3[r][k]).abs() < 0.0015,
                        "{attitude_error:?}"
                    );
                    assert!(
                        (mount_error[r][k] - IDENTITY3[r][k]).abs() < 0.0015,
                        "{mount_error:?}"
                    );
                }
            }
            for r in 0..3 {
                assert!((state.x_e.components[r] - position[r]).abs() < 0.004);
                assert!((state.v_e.components[r] - velocity[r]).abs() < 0.003);
            }
            let p = covariance.to_covariance();
            assert!(p[6..9].iter().any(|row| row[19].abs() > 1e-5));
            assert!(p[15..18].iter().any(|row| row[20].abs() > 1e-5));
        }
    }
}

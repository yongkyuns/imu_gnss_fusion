//! Find a coarse sensor-to-car rotation from averaged gravity and motion.

use crate::fusion_types::{GnssSample, InitialTravelDirection, InitializationConfig, VelocityMode};
use crate::navigation::geodetic::{Car, Sensor};
use crate::navigation::prediction::ImuInput;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use stack_algebra::Float as _;
use stack_algebra::Matrix;
use stack_algebra::robotics::{Rotation, Vector3};

#[derive(Debug, Default)]
pub(crate) struct MountAlignment {
    quiet_force: Vector3<Sensor>,
    quiet_s: f32,
    down: Option<Vector3<Sensor>>,
    force_integral: Vector3<Sensor>,
    baseline: Option<GnssSample>,
    previous_forward: Option<Vector3<Sensor>>,
    fix: Option<GnssSample>,
    pub(crate) imu_end: Option<f64>,
}

impl MountAlignment {
    pub(crate) fn tilt_ready(&self) -> bool {
        self.down.is_some()
    }

    pub(crate) fn imu(
        &mut self,
        input: ImuInput,
        end: f64,
        duration: f32,
        config: &InitializationConfig,
    ) {
        self.imu_end = Some(end);
        let stationary = self.fix.is_some_and(|fix| {
            let age = end - (fix.t_s - f64::from(config.delay_s));
            age <= f64::from(config.motion_window_max_s)
                && speed(fix) <= config.max_stationary_speed_mps
        }) && input.angular_rate.as_vector().norm()
            <= config.max_stationary_gyro_radps
            && (input.specific_force.as_vector().norm() - 9.80665).abs()
                <= config.max_gravity_error_mps2;
        if stationary {
            self.quiet_force += input.specific_force * duration;
            self.quiet_s += duration;
            if self.quiet_s >= config.gravity_duration_s {
                self.down = (-self.quiet_force).normalized();
                self.quiet_force = Vector3::default();
                self.quiet_s = 0.;
            }
        } else {
            self.quiet_force = Vector3::default();
            self.quiet_s = 0.;
        }
        if self.baseline.is_some() {
            self.force_integral += input.specific_force * duration;
        }
    }

    pub(crate) fn already_saw(&self, stamp: f64) -> bool {
        self.fix.is_some_and(|fix| fix.t_s == stamp)
    }

    pub(crate) fn fix(
        &mut self,
        sample: GnssSample,
        config: &InitializationConfig,
    ) -> Option<Rotation<Car, Sensor>> {
        self.fix = Some(sample);
        let Some(down) = self.down else {
            self.restart_span(sample);
            return None;
        };
        let Some(start) = self.baseline else {
            self.restart_span(sample);
            return None;
        };
        let duration = sample.t_s - start.t_s;
        if duration > f64::from(config.motion_window_max_s)
            || start.velocity_mode == VelocityMode::Unavailable
            || sample.velocity_mode == VelocityMode::Unavailable
        {
            self.restart_span(sample);
            return None;
        }

        let [n0, e0, _] = start.vel_ned_mps.into_array();
        let [n1, e1, _] = sample.vel_ned_mps.into_array();
        let [dn, de] = [n1 - n0, e1 - e0];
        let delta = dn.hypot(de);
        // A short, weak speed change cannot identify the forward axis.
        let delta_noise = horizontal_sigma(start).hypot(horizontal_sigma(sample));
        if delta < 0.6_f32.max(3. * delta_noise)
            || speed(start).max(speed(sample)) < config.min_start_speed_mps
        {
            return None;
        }

        let force = self.force_integral;
        self.restart_span(sample);
        let s0 = n0.hypot(e0);
        let s1 = n1.hypot(e1);
        let (north, east) = if s0 >= config.min_start_speed_mps && s1 >= config.min_start_speed_mps
        {
            // The midpoint course is a local approximation. Reject spans
            // whose direction changed by more than about 30 degrees.
            if (n0 * n1 + e0 * e1) < 0.866 * s0 * s1 {
                return None;
            }
            (n0 / s0 + n1 / s1, e0 / s0 + e1 / s1)
        } else if s1 >= s0 {
            (n1, e1)
        } else {
            (n0, e0)
        };
        let direction = match config.initial_travel_direction {
            InitialTravelDirection::Forward => 1.,
            InitialTravelDirection::Reverse => -1.,
        };
        let scale = direction / north.hypot(east);
        let along = scale * (north * dn + east * de);
        let across = scale * (north * de - east * dn);
        let horizontal = force - down * force.dot(&down);
        let measured = horizontal.as_vector().norm();
        if !(0.5 * delta..=2. * delta).contains(&measured) {
            return None;
        }
        let forward = (horizontal * along - down.cross(&horizontal) * across).normalized()?;

        // Require agreement across two non-overlapping IMU spans.
        let previous = self.previous_forward.replace(forward)?;
        if previous.dot(&forward) < 0.94 {
            return None;
        }
        let right = down.cross(&(previous + forward)).normalized()?;
        let forward = right.cross(&down);
        Rotation::from_matrix(Matrix::from_rows([
            forward.into_array(),
            right.into_array(),
            down.into_array(),
        ]))
    }

    fn restart_span(&mut self, sample: GnssSample) {
        self.baseline = Some(sample);
        self.force_integral = Vector3::default();
    }
}

pub(crate) fn speed(sample: GnssSample) -> f32 {
    sample.vel_ned_mps.x.hypot(sample.vel_ned_mps.y)
}

fn horizontal_sigma(sample: GnssSample) -> f32 {
    // The maximum eigenvalue is bounded by the largest absolute row sum.
    if let Some(p) = sample.velocity_covariance_ned {
        ((p[(0, 0)].max(p[(1, 1)])) + p[(0, 1)].abs()).sqrt()
    } else {
        sample.vel_std_mps[0].max(sample.vel_std_mps[1])
    }
}

//! Find a coarse sensor-to-car rotation from averaged gravity and motion.

use crate::fusion_types::{GnssSample, InitialTravelDirection, InitializationConfig, VelocityMode};
use crate::navigation::geodetic::{Car, Sensor};
use crate::navigation::prediction::ImuInput;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use stack_algebra::Float as _;
use stack_algebra::Matrix;
use stack_algebra::robotics::{Rotation, Vector3};

const SPANS: usize = 8;
// Course is only used here to orient the motion span, before navigation starts.
const MIN_COURSE_SPEED_MPS: f32 = 1.5;

#[derive(Clone, Copy, Debug)]
struct MotionSpan {
    stamp_s: f64,
    north: f32,
    east: f32,
    sigma: f32,
    impulse: Vector3<Sensor>,
}

#[derive(Debug, Default)]
pub(crate) struct MountAlignment {
    quiet_force: Vector3<Sensor>,
    quiet_s: f32,
    down: Option<Vector3<Sensor>>,
    force_integral: Vector3<Sensor>,
    spans: [Option<MotionSpan>; SPANS],
    next_span: usize,
    last_span_s: Option<f64>,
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
        if self.last_span_s.is_some() {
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
        let force = core::mem::take(&mut self.force_integral);
        let down = self.down?;
        if sample.velocity_mode == VelocityMode::Unavailable {
            self.clear_spans();
            return None;
        }

        // Use overlapping candidate spans so a manoeuvre across a fixed
        // window boundary is still observed. Only successful spans are
        // consumed, and the two confirming spans never overlap.
        let mut best = None;
        for slot in &mut self.spans {
            let Some(span) = slot else {
                continue;
            };
            let duration = sample.t_s - span.stamp_s;
            let rounding = f64::EPSILON * sample.t_s.abs().max(span.stamp_s.abs());
            if duration - f64::from(config.motion_window_max_s) > rounding {
                *slot = None;
                continue;
            }
            span.impulse += force;
            if let Some((candidate, strength)) =
                span.forward(sample, down, config.initial_travel_direction)
                && best.is_none_or(|(_, previous)| strength > previous)
            {
                best = Some((candidate, strength));
            }
        }

        if best.is_some() {
            self.clear_spans();
        }
        let spacing = f64::from(config.motion_window_max_s) / (SPANS - 1) as f64;
        if self
            .last_span_s
            .is_none_or(|last| sample.t_s - last >= spacing)
        {
            self.spans[self.next_span] = Some(MotionSpan {
                stamp_s: sample.t_s,
                north: sample.vel_ned_mps.x,
                east: sample.vel_ned_mps.y,
                sigma: horizontal_sigma(sample),
                impulse: Vector3::default(),
            });
            self.next_span = (self.next_span + 1) % SPANS;
            self.last_span_s = Some(sample.t_s);
        }

        let (forward, _) = best?;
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

    fn clear_spans(&mut self) {
        self.spans = [None; SPANS];
        self.last_span_s = None;
        self.next_span = 0;
    }
}

impl MotionSpan {
    fn forward(
        &self,
        sample: GnssSample,
        down: Vector3<Sensor>,
        travel_direction: InitialTravelDirection,
    ) -> Option<(Vector3<Sensor>, f32)> {
        let (n0, e0) = (self.north, self.east);
        let [n1, e1, _] = sample.vel_ned_mps.into_array();
        let [dn, de] = [n1 - n0, e1 - e0];
        let delta = dn.hypot(de);
        let delta_noise = self.sigma.hypot(horizontal_sigma(sample));
        let s0 = n0.hypot(e0);
        let s1 = n1.hypot(e1);
        // A short, weak speed change cannot identify the forward axis.
        if delta < 0.6_f32.max(3. * delta_noise) || s0.max(s1) < MIN_COURSE_SPEED_MPS {
            return None;
        }
        let (north, east) = if s0 >= MIN_COURSE_SPEED_MPS && s1 >= MIN_COURSE_SPEED_MPS {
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
        let direction = match travel_direction {
            InitialTravelDirection::Forward => 1.,
            InitialTravelDirection::Reverse => -1.,
        };
        let scale = direction / north.hypot(east);
        let along = scale * (north * dn + east * de);
        let across = scale * (north * de - east * dn);
        let horizontal = self.impulse - down * self.impulse.dot(&down);
        let measured = horizontal.as_vector().norm();
        if !(0.5 * delta..=2. * delta).contains(&measured) {
            return None;
        }
        let forward = (horizontal * along - down.cross(&horizontal) * across).normalized()?;
        Some((forward, delta))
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

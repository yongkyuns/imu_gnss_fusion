use clap::ValueEnum;
use stack_algebra::robotics::{UnitQuaternion, Vector3};
use stack_algebra::{Quaternion, Vector, vector};

use crate::datasets::synthetic_replay::GnssSample;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum SignalSource {
    Ref,
    Meas,
}

impl SignalSource {
    pub fn use_ref_signals(self) -> bool {
        matches!(self, Self::Ref)
    }
}

pub fn quat_from_rpy_deg(roll_deg: f64, pitch_deg: f64, yaw_deg: f64) -> [f64; 4] {
    UnitQuaternion::<f64>::from_euler_zyx(
        roll_deg.to_radians(),
        pitch_deg.to_radians(),
        yaw_deg.to_radians(),
    )
    .map(|q| q.quaternion().into_array())
    .unwrap_or([f64::NAN; 4])
}

pub fn quat_from_rpy_alg_deg(roll_deg: f64, pitch_deg: f64, yaw_deg: f64) -> [f64; 4] {
    quat_from_rpy_deg(roll_deg, pitch_deg, yaw_deg)
}

pub fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    // Legacy recording adapters use an all-zero quaternion as an absent seed.
    if q == [0.0; 4] {
        return Quaternion::<f64>::identity().into_array();
    }
    Quaternion::from_array(q)
        .normalized()
        .map(Quaternion::into_array)
        .unwrap_or([f64::NAN; 4])
}

pub fn quat_conj(q: [f64; 4]) -> [f64; 4] {
    Quaternion::from_array(q).conjugate().into_array()
}

pub fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    quat_normalize((Quaternion::from_array(a) * Quaternion::from_array(b)).into_array())
}

pub fn quat_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    if q == [0.0; 4] {
        return v;
    }
    UnitQuaternion::<f64>::new(q)
        .map(|rotation| (rotation * Vector3::from_array(v)).into_array())
        .unwrap_or([f64::NAN; 3])
}

pub fn quat_angle_deg(a: [f64; 4], b: [f64; 4]) -> f64 {
    let (Some(a), Some(b)) = (UnitQuaternion::<f64>::new(a), UnitQuaternion::<f64>::new(b)) else {
        return f64::NAN;
    };
    a.angular_distance(&b).to_degrees()
}

pub fn axis_angle_deg(a: [f64; 3], b: [f64; 3]) -> f64 {
    let a = Vector::from_array(a);
    let b = Vector::from_array(b);
    let na = a.norm();
    let nb = b.norm();
    if na <= 1.0e-12 || nb <= 1.0e-12 {
        return f64::NAN;
    }
    (a.dot(&b) / (na * nb)).clamp(-1.0, 1.0).acos().to_degrees()
}

pub fn quat_axis_angle_deg(q_est: [f64; 4], q_ref: [f64; 4], axis: [f64; 3]) -> f64 {
    axis_angle_deg(quat_rotate(q_est, axis), quat_rotate(q_ref, axis))
}

pub fn wrap_deg180(mut deg: f64) -> f64 {
    while deg > 180.0 {
        deg -= 360.0;
    }
    while deg <= -180.0 {
        deg += 360.0;
    }
    deg
}

pub fn wrap_rad_pi(mut rad: f64) -> f64 {
    while rad > std::f64::consts::PI {
        rad -= 2.0 * std::f64::consts::PI;
    }
    while rad <= -std::f64::consts::PI {
        rad += 2.0 * std::f64::consts::PI;
    }
    rad
}

pub fn horiz_speed(v_ned_mps: [f64; 3]) -> f64 {
    vector![v_ned_mps[0]; v_ned_mps[1]].norm()
}

pub fn course_rate_deg(prev: GnssSample, curr: GnssSample) -> f64 {
    let dt = (curr.t_s - prev.t_s).max(1.0e-6);
    let course_prev = prev.vel_ned_mps[1].atan2(prev.vel_ned_mps[0]);
    let course_curr = curr.vel_ned_mps[1].atan2(curr.vel_ned_mps[0]);
    wrap_deg180((course_curr - course_prev).to_degrees()) / dt
}

pub fn as_q64(q: [f32; 4]) -> [f64; 4] {
    quat_normalize(q.map(f64::from))
}

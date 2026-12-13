//! Sensor fusion filters for IMU/GNSS experiments.
//!
//! The crate exposes [`SensorFusion`] as the high-level runtime facade, with
//! standalone [`align`] and [`ekf`] modules for focused filter work and
//! diagnostics. Public APIs use SI units unless a field name states otherwise.
//!
//! Frames, quaternions, and errors follow Open Aided Navigation (OAN):
//!
//! - `s`: raw IMU sensor frame.
//! - `c`: car frame, forward-right-down.
//! - `n`: local NED navigation frame used by this runtime.
//! - `C_ns` maps sensor to navigation coordinates: `x_n = C_ns x_s`.
//! - `q_ns` and `q_cs` are scalar-first Hamilton quaternions; products compose
//!   in the same order as their direction cosine matrices.
//! - The nominal attitude `q_ns0..q_ns3` is sensor-to-navigation.
//! - The mount `q_cs0..q_cs3` is sensor-to-car: `x_c = C_cs x_s`.
//!   Car attitude is derived as `q_nc = q_ns * conjugate(q_cs)`.
//! - True-minus-nominal attitude errors are left-multiplied and resolved in
//!   the destination frame: `q_true = delta_q(psi) * q_nominal`.
//! - Sensor correction offsets `b_w` and `b_f` are **added** to measured
//!   angular rate and specific force.
//! - Error-state order is `[delta_p_n, delta_v_n, psi_n, delta_b_f,
//!   delta_b_w, psi_c]` (18 states).
//!
//! Maintained algorithm references live in the Sphinx docs under `docs/algorithms/`.

#![no_std]
#![allow(clippy::needless_range_loop)]

#[cfg(test)]
mod coordinate_conventions;
mod covariance;
pub mod diagnostics;
mod fusion;
mod fusion_types;
mod math;
mod nav;
mod noise;

/// Mount-alignment filter used to estimate the sensor-to-car rotation.
pub mod align;
/// Symbolic EKF model wrapper around generated Rust include files.
#[doc(hidden)]
pub mod generated_ekf {
    pub use crate::ekf::generated::*;
}
/// EKF runtime, public state structs, and standalone state helpers.
pub mod ekf;

pub use diagnostics::{
    FUSION_HEALTH_REASON_CORRECTION_UNSTABLE, FUSION_HEALTH_REASON_COVARIANCE_HIGH,
    FUSION_HEALTH_REASON_GNSS_REJECTING, FUSION_HEALTH_REASON_GNSS_STALE,
    FUSION_HEALTH_REASON_INSUFFICIENT_MOTION, FUSION_HEALTH_REASON_INSUFFICIENT_TIME,
    FUSION_HEALTH_REASON_MOUNT_NOT_READY, FUSION_HEALTH_REASON_MOUNT_UNSTABLE,
    FUSION_HEALTH_REASON_NAV_UNUSABLE, FUSION_HEALTH_REASON_NOT_INITIALIZED,
    FUSION_HEALTH_REASON_NUMERIC_INVALID, FUSION_HEALTH_REASON_SLEEP_GAP,
    FUSION_HEALTH_REASON_TAIL_TOO_SHORT, FusionHealth, FusionHealthMetrics, FusionState,
};
pub use fusion::{
    AlignDebug, Config, GNSS_EVENT_POSITION_ACCURACY_BYPASS,
    GNSS_EVENT_POSITION_CONSECUTIVE_REJECTED, GNSS_EVENT_POSITION_GAP_BYPASS,
    GNSS_EVENT_POSITION_REJECTED, GNSS_EVENT_VELOCITY_ACCURACY_BYPASS,
    GNSS_EVENT_VELOCITY_CONSECUTIVE_REJECTED, GNSS_EVENT_VELOCITY_GAP_BYPASS,
    GNSS_EVENT_VELOCITY_REJECTED, GnssSample, ImuSample, MountMode, SensorFusion, Update,
    VehicleSpeedDirection, VehicleSpeedSample,
};
pub use noise::ProcessNoise;

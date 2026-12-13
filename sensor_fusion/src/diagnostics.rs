//! Navigation health and public lifecycle records.
//! Stability is never inferred solely from covariance shrinkage.

pub const FUSION_HEALTH_REASON_NOT_INITIALIZED: u32 = 1 << 0;
pub const FUSION_HEALTH_REASON_MOUNT_NOT_READY: u32 = 1 << 1;
pub const FUSION_HEALTH_REASON_GNSS_STALE: u32 = 1 << 2;
pub const FUSION_HEALTH_REASON_INSUFFICIENT_TIME: u32 = 1 << 3;
pub const FUSION_HEALTH_REASON_INSUFFICIENT_MOTION: u32 = 1 << 4;
pub const FUSION_HEALTH_REASON_TAIL_TOO_SHORT: u32 = 1 << 5;
pub const FUSION_HEALTH_REASON_MOUNT_UNSTABLE: u32 = 1 << 6;
pub const FUSION_HEALTH_REASON_BIAS_UNSTABLE: u32 = 1 << 7;
pub const FUSION_HEALTH_REASON_COVARIANCE_HIGH: u32 = 1 << 8;
pub const FUSION_HEALTH_REASON_GNSS_REJECTING: u32 = 1 << 9;
pub const FUSION_HEALTH_REASON_NUMERIC_INVALID: u32 = 1 << 10;
pub const FUSION_HEALTH_REASON_SLEEP_GAP: u32 = 1 << 11;
pub const FUSION_HEALTH_REASON_NAV_UNUSABLE: u32 = 1 << 12;

/// Single public lifecycle state for [`crate::SensorFusion`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FusionState {
    /// No usable filter state exists yet.
    #[default]
    NotReady = 0,
    /// Inputs are arriving and alignment/initialization is still in progress.
    Initializing = 1,
    /// Navigation is usable, but not yet stable enough to persist priors.
    Running = 2,
    /// Navigation is usable and invariant states are stable enough to persist.
    Stable = 3,
    /// Navigation is usable, but current input/state diagnostics are unhealthy.
    Degraded = 4,
    /// Navigation is usable but degraded while dead-reckoning after a gap.
    DegradedDeadReckoning = 5,
    /// Calibration priors are retained, but navigation must be reseeded by GNSS.
    AwaitingGnssReseed = 6,
}

/// Scalar diagnostics attached to [`FusionHealth`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FusionHealthMetrics {
    pub post_init_time_s: f32,
    pub distance_m: f32,
    pub mean_speed_mps: f32,
    pub tail_duration_s: f32,
    pub tail_samples: u32,
    pub mount_tail_drift_deg: f32,
    pub mount_tail_std_deg: f32,
    pub gyro_bias_tail_drift_radps: f32,
    pub gyro_bias_tail_std_radps: f32,
    pub accel_bias_tail_drift_mps2: f32,
    pub accel_bias_tail_std_mps2: f32,
    pub mount_sigma_max_deg: f32,
    pub attitude_sigma_max_deg: f32,
    pub recent_gnss_issue_count: u32,
}

/// Current runtime health and convergence verdict.
#[derive(Clone, Copy, Debug, Default)]
pub struct FusionHealth {
    pub state: FusionState,
    pub running: bool,
    pub stable: bool,
    pub degraded: bool,
    pub navigation_usable: bool,
    pub reason_mask: u32,
    pub metrics: FusionHealthMetrics,
}

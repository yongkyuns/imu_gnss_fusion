//! C ABI wrapper for the Rust `sensor_fusion` facade.

use core::ptr;

use road_events::{
    HarshAccelDetector, HarshBehaviorPreset, HarshBrakeDetector, HarshCornerDetector,
    HarshCornerSample, HarshLongitudinalSample, HillConfig, HillDetector, HillKind, HillSample,
    ReverseConfig, ReverseDetector, ReverseSample, RoadRoughnessAnalyzer, RoadRoughnessSample,
    SpeedBumpConfig, SpeedBumpDetector, SpeedBumpSample, TripEventKind, TripSample, TripStats,
};
use sensor_fusion::navigation::geodetic::{Car, Rotation, Sensor, Vector3};
use sensor_fusion::{FusionHealth, FusionState, GnssSample, ImuSample, SensorFusion, Update};
use stack_algebra::{Matrix, Vector, vector};

const ROAD_EVENT_HARSH_ACCELERATION: u32 = 1;
const ROAD_EVENT_HARSH_BRAKING: u32 = 2;
const ROAD_EVENT_HARSH_CORNERING: u32 = 3;
const ROAD_EVENT_REVERSE: u32 = 4;
const ROAD_EVENT_SPEED_BUMP: u32 = 5;
const ROAD_EVENT_UPHILL: u32 = 6;
const ROAD_EVENT_DOWNHILL: u32 = 7;
const ROAD_EVENT_ROAD_SHOCK: u32 = 8;
const ROAD_EVENT_ROUGH_ROAD: u32 = 9;
const SENSOR_FUSION_HARSH_BEHAVIOR_SENSITIVE: u32 = 1;
const SENSOR_FUSION_HARSH_BEHAVIOR_BALANCED: u32 = 2;
const SENSOR_FUSION_HARSH_BEHAVIOR_CONSERVATIVE: u32 = 3;
const SENSOR_FUSION_STATE_NOT_READY: u32 = 0;
const SENSOR_FUSION_STATE_INITIALIZING: u32 = 1;
const SENSOR_FUSION_STATE_RUNNING: u32 = 2;
const SENSOR_FUSION_STATE_STABLE: u32 = 3;
const SENSOR_FUSION_STATE_DEGRADED: u32 = 4;
const SENSOR_FUSION_STATE_DEGRADED_DEAD_RECKONING: u32 = 5;
const SENSOR_FUSION_STATE_AWAITING_GNSS_RESEED: u32 = 6;

pub const SENSOR_FUSION_VELOCITY_THREE_DIMENSIONAL: u32 = 0;
pub const SENSOR_FUSION_VELOCITY_HORIZONTAL: u32 = 1;
pub const SENSOR_FUSION_VELOCITY_UNAVAILABLE: u32 = 2;

/// Per-fix receiver data. Unobserved velocity coordinates carry no observation
/// rows; zero entries in their representative vector are not measurements.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SensorFusionFfiGnssObservation {
    pub t_s: f64,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub height_m: f64,
    pub velocity_ned_mps: [f32; 3],
    pub position_std_m: [f32; 3],
    /// Symmetric row-major covariance in local NED, (m/s)^2.
    pub velocity_covariance_ned: [f32; 9],
    pub velocity_mode: u32,
    pub heading_rad: f32,
    pub heading_is_valid: bool,
}

/// Opaque fusion handle owned by Rust and passed across the C ABI as a pointer.
pub struct SensorFusionFfi {
    inner: SensorFusion,
    last_update: SensorFusionFfiUpdate,
    road_events: RoadEventDetectors,
}

/// Initialization inputs are fixed when the navigation runtime is created.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SensorFusionFfiInitialization {
    /// C_cs maps sensor coordinates into car forward/right/down coordinates.
    pub mount_q_cs: [f32; 4],
    pub mount_is_known: bool,
    /// Initial car heading clockwise from true north, not GNSS course.
    pub heading_prior_rad: f32,
    pub heading_is_known: bool,
}

impl Default for SensorFusionFfiInitialization {
    fn default() -> Self {
        Self {
            mount_q_cs: [1.0, 0.0, 0.0, 0.0],
            mount_is_known: false,
            heading_prior_rad: 0.0,
            heading_is_known: false,
        }
    }
}

impl SensorFusionFfiInitialization {
    fn create(self) -> Result<SensorFusion, sensor_fusion::RuntimeError> {
        let mut config = sensor_fusion::Config::default();
        if self.mount_is_known {
            let rotation = Rotation::new(self.mount_q_cs)
                .ok_or(sensor_fusion::RuntimeError::InvalidConfiguration)?;
            config.initialization.mount_mode = sensor_fusion::MountMode::Manual(rotation);
        }
        config.initialization.heading_prior_rad =
            self.heading_is_known.then_some(self.heading_prior_rad);
        SensorFusion::with_config(config)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SensorFusionFfiUpdate {
    pub state: u32,
    pub mount_ready: bool,
    pub mount_ready_changed: bool,
    pub navigation_usable: bool,
    pub navigation_started: bool,
    pub mount_q_cs_valid: bool,
    pub mount_q_cs: [f32; 4],
    pub gnss_event_mask: u32,
    pub input_error: bool,
}

impl Default for SensorFusionFfiUpdate {
    fn default() -> Self {
        Self {
            state: SENSOR_FUSION_STATE_NOT_READY,
            mount_ready: false,
            mount_ready_changed: false,
            navigation_usable: false,
            navigation_started: false,
            mount_q_cs_valid: false,
            mount_q_cs: [1.0, 0.0, 0.0, 0.0],
            gnss_event_mask: 0,
            input_error: false,
        }
    }
}

impl From<Update> for SensorFusionFfiUpdate {
    fn from(update: Update) -> Self {
        Self {
            state: fusion_state_code(update.state),
            mount_ready: update.mount_ready,
            mount_ready_changed: update.mount_ready_changed,
            navigation_usable: update.navigation_usable,
            navigation_started: update.navigation_started,
            mount_q_cs_valid: update.mount_q_cs.is_some(),
            mount_q_cs: update
                .mount_q_cs
                .map(|rotation| rotation.quaternion().into_array())
                .unwrap_or([1.0, 0.0, 0.0, 0.0]),
            gnss_event_mask: update.gnss_event_mask,
            input_error: update.error.is_some(),
        }
    }
}

impl SensorFusionFfiUpdate {
    fn from_fusion_state(fusion: &SensorFusion) -> Self {
        let health = fusion.health();
        let mount_q_cs = fusion.mount_q_cs();

        Self {
            state: fusion_state_code(health.state),
            mount_ready: fusion.mount_ready(),
            navigation_usable: health.navigation_usable,
            mount_q_cs_valid: mount_q_cs.is_some(),
            mount_q_cs: mount_q_cs
                .map(|rotation| rotation.quaternion().into_array())
                .unwrap_or([1.0, 0.0, 0.0, 0.0]),
            ..Self::default()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SensorFusionFfiHealth {
    pub state: u32,
    pub running: bool,
    pub stable: bool,
    pub degraded: bool,
    pub navigation_usable: bool,
    pub reason_mask: u32,
    pub post_init_time_s: f32,
    pub distance_m: f32,
    pub mean_speed_mps: f32,
    pub tail_duration_s: f32,
    pub tail_samples: u32,
    pub mount_tail_drift_deg: f32,
    pub mount_tail_std_deg: f32,
    pub gyro_correction_tail_drift_radps: f32,
    pub gyro_correction_tail_std_radps: f32,
    pub accel_correction_tail_drift_mps2: f32,
    pub accel_correction_tail_std_mps2: f32,
    pub mount_sigma_max_deg: f32,
    pub attitude_sigma_max_deg: f32,
    pub recent_gnss_issue_count: u32,
}

impl From<FusionHealth> for SensorFusionFfiHealth {
    fn from(health: FusionHealth) -> Self {
        Self {
            state: fusion_state_code(health.state),
            running: health.running,
            stable: health.stable,
            degraded: health.degraded,
            navigation_usable: health.navigation_usable,
            reason_mask: health.reason_mask,
            post_init_time_s: health.metrics.post_init_time_s,
            distance_m: health.metrics.distance_m,
            mean_speed_mps: health.metrics.mean_speed_mps,
            tail_duration_s: health.metrics.tail_duration_s,
            tail_samples: health.metrics.tail_samples,
            mount_tail_drift_deg: health.metrics.mount_tail_drift_deg,
            mount_tail_std_deg: health.metrics.mount_tail_std_deg,
            gyro_correction_tail_drift_radps: health.metrics.gyro_bias_tail_drift_radps,
            gyro_correction_tail_std_radps: health.metrics.gyro_bias_tail_std_radps,
            accel_correction_tail_drift_mps2: health.metrics.accel_bias_tail_drift_mps2,
            accel_correction_tail_std_mps2: health.metrics.accel_bias_tail_std_mps2,
            mount_sigma_max_deg: health.metrics.mount_sigma_max_deg,
            attitude_sigma_max_deg: health.metrics.attitude_sigma_max_deg,
            recent_gnss_issue_count: health.metrics.recent_gnss_issue_count,
        }
    }
}

fn fusion_state_code(state: FusionState) -> u32 {
    match state {
        FusionState::NotReady => SENSOR_FUSION_STATE_NOT_READY,
        FusionState::Initializing => SENSOR_FUSION_STATE_INITIALIZING,
        FusionState::Running => SENSOR_FUSION_STATE_RUNNING,
        FusionState::Stable => SENSOR_FUSION_STATE_STABLE,
        FusionState::Degraded => SENSOR_FUSION_STATE_DEGRADED,
        FusionState::DegradedDeadReckoning => SENSOR_FUSION_STATE_DEGRADED_DEAD_RECKONING,
        FusionState::AwaitingGnssReseed => SENSOR_FUSION_STATE_AWAITING_GNSS_RESEED,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SensorFusionFfiNavigationSnapshot {
    pub mount_ready: bool,
    pub initialized: bool,
    /// Exact physical epoch of the fixed-lag navigation state.
    pub epoch_s: f64,
    pub q_nc0: f32,
    pub q_nc1: f32,
    pub q_nc2: f32,
    pub q_nc3: f32,
    /// Derived sensor-to-anchor-NED attitude, q_ns = q_nc * q_cs.
    pub q_ns0: f32,
    pub q_ns1: f32,
    pub q_ns2: f32,
    pub q_ns3: f32,
    pub vel_n_mps: f32,
    pub vel_e_mps: f32,
    pub vel_d_mps: f32,
    pub pos_n_m: f32,
    pub pos_e_m: f32,
    pub pos_d_m: f32,
    pub gyro_correction_x_radps: f32,
    pub gyro_correction_y_radps: f32,
    pub gyro_correction_z_radps: f32,
    pub accelerometer_correction_x_mps2: f32,
    pub accelerometer_correction_y_mps2: f32,
    pub accelerometer_correction_z_mps2: f32,
    pub q_cs0: f32,
    pub q_cs1: f32,
    pub q_cs2: f32,
    pub q_cs3: f32,
    pub position_lla_valid: bool,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub height_m: f64,
}

impl Default for SensorFusionFfiNavigationSnapshot {
    fn default() -> Self {
        Self {
            mount_ready: false,
            initialized: false,
            epoch_s: 0.0,
            q_nc0: 1.0,
            q_nc1: 0.0,
            q_nc2: 0.0,
            q_nc3: 0.0,
            q_ns0: 1.0,
            q_ns1: 0.0,
            q_ns2: 0.0,
            q_ns3: 0.0,
            vel_n_mps: 0.0,
            vel_e_mps: 0.0,
            vel_d_mps: 0.0,
            pos_n_m: 0.0,
            pos_e_m: 0.0,
            pos_d_m: 0.0,
            gyro_correction_x_radps: 0.0,
            gyro_correction_y_radps: 0.0,
            gyro_correction_z_radps: 0.0,
            accelerometer_correction_x_mps2: 0.0,
            accelerometer_correction_y_mps2: 0.0,
            accelerometer_correction_z_mps2: 0.0,
            q_cs0: 1.0,
            q_cs1: 0.0,
            q_cs2: 0.0,
            q_cs3: 0.0,
            position_lla_valid: false,
            lat_deg: 0.0,
            lon_deg: 0.0,
            height_m: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SensorFusionFfiAlignProgress {
    pub valid: bool,
    pub coarse_ready: bool,
    pub tilt_ready: bool,
    pub yaw_ready: bool,
    pub roll_sigma_deg: f32,
    pub pitch_sigma_deg: f32,
    pub yaw_sigma_deg: f32,
    pub progress: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SensorFusionFfiRoadEvent {
    pub kind: u32,
    pub t_s: f32,
    pub start_t_s: f32,
    pub end_t_s: f32,
    pub duration_s: f32,
    pub value: f32,
    pub confidence: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SensorFusionFfiTripSummary {
    pub sample_count: u32,
    pub invalid_sample_count: u32,
    pub data_gap_count: u32,
    pub max_sample_gap_s: f32,
    pub total_gap_duration_s: f32,
    pub duration_s: f32,
    pub moving_duration_s: f32,
    pub stationary_duration_s: f32,
    pub distance_m: f32,
    pub reverse_duration_s: f32,
    pub reverse_distance_m: f32,
    pub uphill_distance_m: f32,
    pub downhill_distance_m: f32,
    pub elevation_gain_m: f32,
    pub elevation_loss_m: f32,
    pub mean_speed_mps: f32,
    pub moving_mean_speed_mps: f32,
    pub peak_speed_mps: f32,
    pub peak_accel_mps2: f32,
    pub peak_decel_mps2: f32,
    pub peak_lateral_accel_mps2: f32,
    pub rolling_speed_mps: f32,
    pub rolling_abs_longitudinal_accel_mps2: f32,
    pub rolling_abs_lateral_accel_mps2: f32,
    pub speed_bumps: u32,
    pub road_shocks: u32,
    pub rough_road_events: u32,
    pub uphill_events: u32,
    pub downhill_events: u32,
    pub reverse_events: u32,
    pub harsh_acceleration_events: u32,
    pub harsh_braking_events: u32,
    pub harsh_cornering_events: u32,
    pub speed_bumps_per_km: f32,
    pub road_shocks_per_km: f32,
    pub rough_road_events_per_km: f32,
    pub harsh_events_per_km: f32,
    pub reverse_seconds_per_km: f32,
}

#[derive(Clone, Debug)]
struct RoadEventDetectors {
    speed_bump: SpeedBumpDetector,
    roughness: RoadRoughnessAnalyzer,
    hill: HillDetector,
    reverse: ReverseDetector,
    harsh_accel: HarshAccelDetector,
    harsh_brake: HarshBrakeDetector,
    harsh_corner: HarshCornerDetector,
    trip_stats: TripStats,
    harsh_behavior_preset: HarshBehaviorPreset,
}

impl RoadEventDetectors {
    fn new() -> Self {
        Self::new_with_harsh_behavior(HarshBehaviorPreset::Balanced)
    }

    fn new_with_harsh_behavior(harsh_behavior_preset: HarshBehaviorPreset) -> Self {
        let harsh_behavior = harsh_behavior_preset.configs();
        Self {
            speed_bump: SpeedBumpDetector::new(SpeedBumpConfig::default()),
            roughness: RoadRoughnessAnalyzer::default(),
            hill: HillDetector::new(HillConfig::default()),
            reverse: ReverseDetector::new(ReverseConfig::default()),
            harsh_accel: HarshAccelDetector::new(harsh_behavior.accel),
            harsh_brake: HarshBrakeDetector::new(harsh_behavior.brake),
            harsh_corner: HarshCornerDetector::new(harsh_behavior.corner),
            trip_stats: TripStats::default(),
            harsh_behavior_preset,
        }
    }

    fn reset(&mut self) {
        *self = Self::new_with_harsh_behavior(self.harsh_behavior_preset);
    }

    fn set_harsh_behavior_preset(&mut self, preset: HarshBehaviorPreset) {
        if preset == self.harsh_behavior_preset {
            return;
        }
        let harsh_behavior = preset.configs();
        self.harsh_accel = HarshAccelDetector::new(harsh_behavior.accel);
        self.harsh_brake = HarshBrakeDetector::new(harsh_behavior.brake);
        self.harsh_corner = HarshCornerDetector::new(harsh_behavior.corner);
        self.harsh_behavior_preset = preset;
    }
}

impl SensorFusionFfi {
    fn new(inner: SensorFusion) -> Self {
        let last_update = SensorFusionFfiUpdate::from_fusion_state(&inner);
        Self {
            inner,
            last_update,
            road_events: RoadEventDetectors::new(),
        }
    }

    fn status(&self) -> SensorFusionFfiUpdate {
        let mut status = SensorFusionFfiUpdate::from_fusion_state(&self.inner);
        status.mount_ready_changed = self.last_update.mount_ready_changed;
        status.navigation_started = self.last_update.navigation_started;
        status.gnss_event_mask = self.last_update.gnss_event_mask;
        status.input_error = self.last_update.input_error;
        status
    }

    fn reset(&mut self, inner: SensorFusion) {
        self.inner = inner;
        self.last_update = SensorFusionFfiUpdate::from_fusion_state(&self.inner);
        self.road_events.reset();
    }

    fn store_update(&mut self, update: Update) -> SensorFusionFfiUpdate {
        self.last_update = update.into();
        self.status()
    }
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions.
pub unsafe extern "C" fn sensor_fusion_set_harsh_behavior_preset(
    handle: *mut SensorFusionFfi,
    preset: u32,
) -> bool {
    let Some(fusion) = fusion_mut(handle) else {
        return false;
    };
    let Some(preset) = harsh_behavior_preset_from_ffi(preset) else {
        return false;
    };
    fusion.road_events.set_harsh_behavior_preset(preset);
    true
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions. When `out` is non-null, it must point to writable memory
/// for at least `max_events` `SensorFusionFfiRoadEvent` values.
pub unsafe extern "C" fn sensor_fusion_process_road_event_motion(
    handle: *mut SensorFusionFfi,
    t_s: f32,
    forward_velocity_mps: f32,
    ground_speed_mps: f32,
    longitudinal_accel_mps2: f32,
    longitudinal_accel_valid: bool,
    _yaw_rate_radps: f32,
    _yaw_rate_valid: bool,
    pitch_deg: f32,
    pitch_valid: bool,
    lateral_accel_mps2: f32,
    lateral_accel_valid: bool,
    vertical_accel_mps2: f32,
    vertical_accel_valid: bool,
    out: *mut SensorFusionFfiRoadEvent,
    max_events: usize,
) -> usize {
    let Some(fusion) = fusion_mut(handle) else {
        return 0;
    };
    if out.is_null() || max_events == 0 || !t_s.is_finite() {
        return 0;
    }

    let mut writer = RoadEventWriter {
        out,
        max_events,
        len: 0,
    };

    fusion.road_events.trip_stats.update_motion(TripSample {
        t_s,
        speed_mps: ground_speed_mps.max(0.0),
        forward_velocity_mps,
        height_m: None,
        height_frame_id: 0,
        longitudinal_accel_mps2: if longitudinal_accel_valid {
            longitudinal_accel_mps2
        } else {
            0.0
        },
        lateral_accel_mps2: if lateral_accel_valid {
            lateral_accel_mps2
        } else {
            0.0
        },
    });

    let longitudinal = HarshLongitudinalSample {
        t_s,
        forward_velocity_mps,
    };
    if let Some(event) = fusion.road_events.harsh_accel.update(longitudinal) {
        fusion
            .road_events
            .trip_stats
            .record_event(TripEventKind::HarshAcceleration);
        writer.push(SensorFusionFfiRoadEvent {
            kind: ROAD_EVENT_HARSH_ACCELERATION,
            t_s: event.end_t_s,
            start_t_s: event.start_t_s,
            end_t_s: event.end_t_s,
            duration_s: event.duration_s,
            value: event.peak_accel_mps2,
            confidence: 0.9,
        });
    }
    if let Some(event) = fusion.road_events.harsh_brake.update(longitudinal) {
        fusion
            .road_events
            .trip_stats
            .record_event(TripEventKind::HarshBraking);
        writer.push(SensorFusionFfiRoadEvent {
            kind: ROAD_EVENT_HARSH_BRAKING,
            t_s: event.end_t_s,
            start_t_s: event.start_t_s,
            end_t_s: event.end_t_s,
            duration_s: event.duration_s,
            value: event.peak_accel_mps2,
            confidence: 0.9,
        });
    }
    if let Some(event) = fusion.road_events.reverse.update(ReverseSample {
        t_s,
        forward_velocity_mps,
    }) {
        fusion
            .road_events
            .trip_stats
            .record_event(TripEventKind::Reverse);
        writer.push(SensorFusionFfiRoadEvent {
            kind: ROAD_EVENT_REVERSE,
            t_s: event.end_t_s,
            start_t_s: event.start_t_s,
            end_t_s: event.end_t_s,
            duration_s: event.duration_s,
            value: event.peak_reverse_speed_mps,
            confidence: 0.9,
        });
    }
    if lateral_accel_valid
        && let Some(event) = fusion.road_events.harsh_corner.update(HarshCornerSample {
            t_s,
            speed_mps: ground_speed_mps,
            lateral_accel_mps2,
        })
    {
        fusion
            .road_events
            .trip_stats
            .record_event(TripEventKind::HarshCornering);
        writer.push(SensorFusionFfiRoadEvent {
            kind: ROAD_EVENT_HARSH_CORNERING,
            t_s: event.end_t_s,
            start_t_s: event.start_t_s,
            end_t_s: event.end_t_s,
            duration_s: event.duration_s,
            value: event.peak_lateral_accel_mps2,
            confidence: 0.9,
        });
    }
    if pitch_valid
        && let Some(event) = fusion.road_events.hill.update(HillSample {
            t_s,
            speed_mps: ground_speed_mps,
            pitch_deg,
        })
    {
        fusion
            .road_events
            .trip_stats
            .record_event(match event.kind {
                HillKind::Uphill => TripEventKind::Uphill,
                HillKind::Downhill => TripEventKind::Downhill,
            });
        writer.push(SensorFusionFfiRoadEvent {
            kind: match event.kind {
                HillKind::Uphill => ROAD_EVENT_UPHILL,
                HillKind::Downhill => ROAD_EVENT_DOWNHILL,
            },
            t_s: event.end_t_s,
            start_t_s: event.start_t_s,
            end_t_s: event.end_t_s,
            duration_s: event.duration_s,
            value: event.mean_pitch_deg,
            confidence: 0.9,
        });
    }
    if pitch_valid && vertical_accel_valid {
        let (_, event) = fusion.road_events.speed_bump.update(SpeedBumpSample {
            t_s,
            speed_mps: ground_speed_mps,
            pitch_deg,
            vertical_accel_mps2,
        });
        if let Some(event) = event {
            fusion
                .road_events
                .trip_stats
                .record_event(TripEventKind::SpeedBump);
            writer.push(SensorFusionFfiRoadEvent {
                kind: ROAD_EVENT_SPEED_BUMP,
                t_s: event.t_s,
                start_t_s: event.t_s - event.duration_s * 0.5,
                end_t_s: event.t_s + event.duration_s * 0.5,
                duration_s: event.duration_s,
                value: event.peak_abs_pitch_deg,
                confidence: event.confidence,
            });
        }
    }
    if vertical_accel_valid
        && let Some(update) = fusion
            .road_events
            .roughness
            .update_with_events(RoadRoughnessSample {
                t_s,
                speed_mps: ground_speed_mps,
                vertical_accel_mps2,
            })
    {
        if let Some(event) = update.roughness_event {
            fusion
                .road_events
                .trip_stats
                .record_event(TripEventKind::RoughRoad);
            writer.push(SensorFusionFfiRoadEvent {
                kind: ROAD_EVENT_ROUGH_ROAD,
                t_s: event.end_t_s,
                start_t_s: event.start_t_s,
                end_t_s: event.end_t_s,
                duration_s: event.duration_s,
                value: event.peak_roughness_rms_mps2,
                confidence: 0.9,
            });
        }
        if let Some(event) = update.shock_event {
            fusion
                .road_events
                .trip_stats
                .record_event(TripEventKind::RoadShock);
            writer.push(SensorFusionFfiRoadEvent {
                kind: ROAD_EVENT_ROAD_SHOCK,
                t_s: event.end_t_s,
                start_t_s: event.start_t_s,
                end_t_s: event.end_t_s,
                duration_s: event.duration_s,
                value: event.peak_abs_vertical_accel_mps2,
                confidence: 0.9,
            });
        }
    }

    writer.len
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions. `out` must be either null or point to writable memory for
/// one `SensorFusionFfiTripSummary`.
pub unsafe extern "C" fn sensor_fusion_snapshot_trip_summary(
    handle: *const SensorFusionFfi,
    out: *mut SensorFusionFfiTripSummary,
) -> bool {
    let Some(fusion) = fusion_ref(handle) else {
        return false;
    };
    if out.is_null() {
        return false;
    }
    let summary = fusion.road_events.trip_stats.summary();
    unsafe {
        ptr::write(
            out,
            SensorFusionFfiTripSummary {
                sample_count: summary.sample_count,
                invalid_sample_count: summary.invalid_sample_count,
                data_gap_count: summary.data_gap_count,
                max_sample_gap_s: summary.max_sample_gap_s,
                total_gap_duration_s: summary.total_gap_duration_s,
                duration_s: summary.duration_s,
                moving_duration_s: summary.moving_duration_s,
                stationary_duration_s: summary.stationary_duration_s,
                distance_m: summary.distance_m,
                reverse_duration_s: summary.reverse_duration_s,
                reverse_distance_m: summary.reverse_distance_m,
                uphill_distance_m: 0.0,
                downhill_distance_m: 0.0,
                elevation_gain_m: summary.elevation_gain_m,
                elevation_loss_m: summary.elevation_loss_m,
                mean_speed_mps: summary.mean_speed_mps,
                moving_mean_speed_mps: summary.moving_mean_speed_mps,
                peak_speed_mps: summary.peak_speed_mps,
                peak_accel_mps2: summary.peak_accel_mps2,
                peak_decel_mps2: summary.peak_decel_mps2,
                peak_lateral_accel_mps2: summary.peak_lateral_accel_mps2,
                rolling_speed_mps: summary.rolling_speed_mps,
                rolling_abs_longitudinal_accel_mps2: summary.rolling_abs_longitudinal_accel_mps2,
                rolling_abs_lateral_accel_mps2: summary.rolling_abs_lateral_accel_mps2,
                speed_bumps: summary.events.speed_bumps,
                road_shocks: summary.events.road_shocks,
                rough_road_events: summary.events.rough_road,
                uphill_events: summary.events.uphill,
                downhill_events: summary.events.downhill,
                reverse_events: summary.events.reverse,
                harsh_acceleration_events: summary.events.harsh_acceleration,
                harsh_braking_events: summary.events.harsh_braking,
                harsh_cornering_events: summary.events.harsh_cornering,
                speed_bumps_per_km: summary.speed_bumps_per_km,
                road_shocks_per_km: summary.road_shocks_per_km,
                rough_road_events_per_km: summary.rough_road_events_per_km,
                harsh_events_per_km: summary.harsh_events_per_km,
                reverse_seconds_per_km: summary.reverse_seconds_per_km,
            },
        );
    }
    true
}

struct RoadEventWriter {
    out: *mut SensorFusionFfiRoadEvent,
    max_events: usize,
    len: usize,
}

impl RoadEventWriter {
    fn push(&mut self, event: SensorFusionFfiRoadEvent) {
        if self.len >= self.max_events {
            return;
        }
        unsafe {
            ptr::write(self.out.add(self.len), event);
        }
        self.len += 1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sensor_fusion_create_navigation(
    initialization: SensorFusionFfiInitialization,
) -> *mut SensorFusionFfi {
    match initialization.create() {
        Ok(fusion) => Box::into_raw(Box::new(SensorFusionFfi::new(fusion))),
        Err(_) => ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
/// # Safety
/// `handle` must be null or a live pointer returned by this crate's create functions.
/// An invalid profile leaves the existing navigation runtime unchanged.
pub unsafe extern "C" fn sensor_fusion_reset_navigation(
    handle: *mut SensorFusionFfi,
    initialization: SensorFusionFfiInitialization,
) -> bool {
    let Some(fusion) = fusion_mut(handle) else {
        return false;
    };
    match initialization.create() {
        Ok(replacement) => {
            fusion.reset(replacement);
            true
        }
        Err(_) => false,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sensor_fusion_create_navigation_auto() -> *mut SensorFusionFfi {
    Box::into_raw(Box::new(SensorFusionFfi::new(SensorFusion::new())))
}

#[unsafe(no_mangle)]
pub extern "C" fn sensor_fusion_create_navigation_manual(
    qw: f32,
    qx: f32,
    qy: f32,
    qz: f32,
) -> *mut SensorFusionFfi {
    let Some(q_cs) = Rotation::<Car, Sensor>::new([qw, qx, qy, qz]) else {
        return ptr::null_mut();
    };
    match SensorFusion::with_mount_q_cs(q_cs) {
        Ok(fusion) => Box::into_raw(Box::new(SensorFusionFfi::new(fusion))),
        Err(_) => ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must be either null or a pointer returned by this crate's create
/// functions that has not already been destroyed.
pub unsafe extern "C" fn sensor_fusion_destroy(handle: *mut SensorFusionFfi) {
    if handle.is_null() {
        return;
    }

    unsafe {
        drop(Box::from_raw(handle));
    }
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions.
pub unsafe extern "C" fn sensor_fusion_reset_navigation_auto(handle: *mut SensorFusionFfi) {
    let Some(fusion) = fusion_mut(handle) else {
        return;
    };
    fusion.reset(SensorFusion::new());
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions.
pub unsafe extern "C" fn sensor_fusion_reset_navigation_manual(
    handle: *mut SensorFusionFfi,
    qw: f32,
    qx: f32,
    qy: f32,
    qz: f32,
) -> bool {
    let Some(fusion) = fusion_mut(handle) else {
        return false;
    };
    let Some(q_cs) = Rotation::<Car, Sensor>::new([qw, qx, qy, qz]) else {
        return false;
    };
    match SensorFusion::with_mount_q_cs(q_cs) {
        Ok(replacement) => {
            fusion.reset(replacement);
            true
        }
        Err(_) => false,
    }
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions.
pub unsafe extern "C" fn sensor_fusion_snapshot_status(
    handle: *const SensorFusionFfi,
) -> SensorFusionFfiUpdate {
    let Some(fusion) = fusion_ref(handle) else {
        return SensorFusionFfiUpdate::default();
    };
    fusion.status()
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions.
pub unsafe extern "C" fn sensor_fusion_snapshot_health(
    handle: *const SensorFusionFfi,
) -> SensorFusionFfiHealth {
    let Some(fusion) = fusion_ref(handle) else {
        return SensorFusionFfiHealth::default();
    };
    fusion.inner.health().into()
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions.
pub unsafe extern "C" fn sensor_fusion_end_trip(
    handle: *mut SensorFusionFfi,
) -> SensorFusionFfiUpdate {
    let Some(fusion) = fusion_mut(handle) else {
        return SensorFusionFfiUpdate::default();
    };
    let update = fusion.inner.end_trip();
    fusion.store_update(update)
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions.
pub unsafe extern "C" fn sensor_fusion_process_imu(
    handle: *mut SensorFusionFfi,
    t_s: f64,
    ax: f32,
    ay: f32,
    az: f32,
    gx: f32,
    gy: f32,
    gz: f32,
) -> SensorFusionFfiUpdate {
    let Some(fusion) = fusion_mut(handle) else {
        return SensorFusionFfiUpdate::default();
    };

    let update = fusion.inner.process_imu(ImuSample {
        t_s,
        gyro_radps: Vector3::new(gx, gy, gz),
        accel_mps2: Vector3::new(ax, ay, az),
    });
    fusion.store_update(update)
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions.
pub unsafe extern "C" fn sensor_fusion_process_gnss(
    handle: *mut SensorFusionFfi,
    t_s: f64,
    lat_deg: f64,
    lon_deg: f64,
    height_m: f64,
    vn: f32,
    ve: f32,
    vd: f32,
    pos_std_n: f32,
    pos_std_e: f32,
    pos_std_d: f32,
    vel_std_n: f32,
    vel_std_e: f32,
    vel_std_d: f32,
    heading_rad: f32,
    is_heading_valid: bool,
) -> SensorFusionFfiUpdate {
    let Some(fusion) = fusion_mut(handle) else {
        return SensorFusionFfiUpdate::default();
    };

    let update = fusion.inner.process_gnss(GnssSample {
        t_s,
        lat_deg,
        lon_deg,
        height_m,
        vel_ned_mps: Vector3::new(vn, ve, vd),
        pos_std_m: vector![pos_std_n; pos_std_e; pos_std_d],
        vel_std_mps: vector![vel_std_n; vel_std_e; vel_std_d],
        heading_rad: is_heading_valid.then_some(heading_rad),
        velocity_mode: sensor_fusion::VelocityMode::ThreeDimensional,
        velocity_covariance_ned: None,
    });
    fusion.store_update(update)
}

#[unsafe(no_mangle)]
/// # Safety
/// `handle` must be null or a live pointer returned by this crate's create functions.
pub unsafe extern "C" fn sensor_fusion_process_gnss_observation(
    handle: *mut SensorFusionFfi,
    observation: SensorFusionFfiGnssObservation,
) -> SensorFusionFfiUpdate {
    let Some(fusion) = fusion_mut(handle) else {
        return SensorFusionFfiUpdate::default();
    };
    let mode = match observation.velocity_mode {
        SENSOR_FUSION_VELOCITY_THREE_DIMENSIONAL => sensor_fusion::VelocityMode::ThreeDimensional,
        SENSOR_FUSION_VELOCITY_HORIZONTAL => sensor_fusion::VelocityMode::Horizontal,
        SENSOR_FUSION_VELOCITY_UNAVAILABLE => sensor_fusion::VelocityMode::Unavailable,
        _ => {
            return fusion.store_update(Update {
                error: Some(sensor_fusion::RuntimeError::InvalidInput),
                ..Update::default()
            });
        }
    };
    let covariance =
        Matrix::from_fn(|row, column| observation.velocity_covariance_ned[3 * row + column]);
    let update = fusion.inner.process_gnss(GnssSample {
        t_s: observation.t_s,
        lat_deg: observation.lat_deg,
        lon_deg: observation.lon_deg,
        height_m: observation.height_m,
        vel_ned_mps: Vector3::from_array(observation.velocity_ned_mps),
        pos_std_m: Vector::from_array(observation.position_std_m),
        vel_std_mps: Vector::zeros(), // Unused: this entry point supplies the covariance.
        velocity_mode: mode,
        velocity_covariance_ned: Some(covariance),
        heading_rad: observation
            .heading_is_valid
            .then_some(observation.heading_rad),
    });
    fusion.store_update(update)
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions. When non-null, `out` must point to writable memory for one
/// `SensorFusionFfiNavigationSnapshot`.
pub unsafe extern "C" fn sensor_fusion_snapshot_navigation(
    handle: *const SensorFusionFfi,
    out: *mut SensorFusionFfiNavigationSnapshot,
) -> bool {
    if out.is_null() {
        return false;
    }

    let snapshot = navigation_snapshot(handle);
    unsafe {
        ptr::write(out, snapshot);
    }
    snapshot.initialized
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must be either null or a valid pointer returned by this crate's
/// create functions. When non-null, `out` must point to writable memory for one
/// `SensorFusionFfiAlignProgress`.
pub unsafe extern "C" fn sensor_fusion_snapshot_align_progress(
    handle: *const SensorFusionFfi,
    out: *mut SensorFusionFfiAlignProgress,
) -> bool {
    if out.is_null() {
        return false;
    }
    let Some(fusion) = fusion_ref(handle) else {
        unsafe {
            ptr::write(out, SensorFusionFfiAlignProgress::default());
        }
        return false;
    };
    let Some(navigation) = fusion.inner.navigation() else {
        unsafe {
            ptr::write(out, SensorFusionFfiAlignProgress::default());
        }
        return false;
    };
    let variances = navigation.covariance().variances();
    let ready = fusion.inner.mount_ready();
    let readiness = fusion.inner.alignment_readiness();
    unsafe {
        ptr::write(
            out,
            SensorFusionFfiAlignProgress {
                valid: true,
                coarse_ready: ready,
                tilt_ready: readiness.tilt_ready,
                yaw_ready: readiness.yaw_ready,
                progress: if ready { 1.0 } else { f32::NAN },
                roll_sigma_deg: variances[15].sqrt().to_degrees(),
                pitch_sigma_deg: variances[16].sqrt().to_degrees(),
                yaw_sigma_deg: variances[17].sqrt().to_degrees(),
            },
        );
    }
    true
}

fn fusion_mut(handle: *mut SensorFusionFfi) -> Option<&'static mut SensorFusionFfi> {
    if handle.is_null() {
        None
    } else {
        unsafe { handle.as_mut() }
    }
}

fn fusion_ref(handle: *const SensorFusionFfi) -> Option<&'static SensorFusionFfi> {
    if handle.is_null() {
        None
    } else {
        unsafe { handle.as_ref() }
    }
}

fn harsh_behavior_preset_from_ffi(preset: u32) -> Option<HarshBehaviorPreset> {
    match preset {
        SENSOR_FUSION_HARSH_BEHAVIOR_SENSITIVE => Some(HarshBehaviorPreset::Sensitive),
        SENSOR_FUSION_HARSH_BEHAVIOR_BALANCED => Some(HarshBehaviorPreset::Balanced),
        SENSOR_FUSION_HARSH_BEHAVIOR_CONSERVATIVE => Some(HarshBehaviorPreset::Conservative),
        _ => None,
    }
}

fn navigation_snapshot(handle: *const SensorFusionFfi) -> SensorFusionFfiNavigationSnapshot {
    let Some(fusion) = fusion_ref(handle) else {
        return SensorFusionFfiNavigationSnapshot::default();
    };
    let mut snapshot = SensorFusionFfiNavigationSnapshot {
        mount_ready: fusion.inner.mount_ready(),
        ..SensorFusionFfiNavigationSnapshot::default()
    };
    let Some(solution) = fusion.inner.motion() else {
        return snapshot;
    };
    snapshot.initialized = true;
    [
        snapshot.q_ns0,
        snapshot.q_ns1,
        snapshot.q_ns2,
        snapshot.q_ns3,
    ] = (solution.q_nc * solution.mount_q_cs)
        .quaternion()
        .into_array();
    snapshot.epoch_s = solution.epoch_s;
    [
        snapshot.q_nc0,
        snapshot.q_nc1,
        snapshot.q_nc2,
        snapshot.q_nc3,
    ] = solution.q_nc.quaternion().into_array();
    [snapshot.vel_n_mps, snapshot.vel_e_mps, snapshot.vel_d_mps] = solution.velocity_n.into_array();
    [snapshot.pos_n_m, snapshot.pos_e_m, snapshot.pos_d_m] = solution.position_ned_m.into_array();
    [
        snapshot.gyro_correction_x_radps,
        snapshot.gyro_correction_y_radps,
        snapshot.gyro_correction_z_radps,
    ] = solution.gyro_correction.into_array();
    [
        snapshot.accelerometer_correction_x_mps2,
        snapshot.accelerometer_correction_y_mps2,
        snapshot.accelerometer_correction_z_mps2,
    ] = solution.accelerometer_correction.into_array();
    [
        snapshot.q_cs0,
        snapshot.q_cs1,
        snapshot.q_cs2,
        snapshot.q_cs3,
    ] = solution.mount_q_cs.quaternion().into_array();
    if let Some(lla) = fusion.inner.position_lla_f64() {
        snapshot.position_lla_valid = true;
        [snapshot.lat_deg, snapshot.lon_deg, snapshot.height_m] = lla;
    }
    snapshot
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_handles_return_defaults() {
        let update = unsafe {
            sensor_fusion_process_imu(ptr::null_mut(), 0.0, 0.0, 0.0, 9.80665, 0.0, 0.0, 0.0)
        };
        assert!(!update.navigation_usable);

        let status = unsafe { sensor_fusion_snapshot_status(ptr::null()) };
        assert!(!status.mount_ready);
        assert!(!status.navigation_usable);
        assert!(!status.navigation_usable);
        assert!(!status.mount_q_cs_valid);
        assert_eq!(status.mount_q_cs, [1.0, 0.0, 0.0, 0.0]);

        let health = unsafe { sensor_fusion_snapshot_health(ptr::null()) };
        assert_eq!(health.state, SENSOR_FUSION_STATE_NOT_READY);
        assert!(!health.running);
        assert!(!health.stable);
        assert!(!health.degraded);

        let mut snapshot = SensorFusionFfiNavigationSnapshot {
            lat_deg: 42.0,
            ..SensorFusionFfiNavigationSnapshot::default()
        };
        assert!(!unsafe { sensor_fusion_snapshot_navigation(ptr::null(), &mut snapshot) });
        assert_eq!(snapshot.lat_deg, 0.0);

        let mut align = SensorFusionFfiAlignProgress {
            valid: true,
            roll_sigma_deg: 42.0,
            ..SensorFusionFfiAlignProgress::default()
        };
        assert!(!unsafe { sensor_fusion_snapshot_align_progress(ptr::null(), &mut align) });
        assert!(!align.valid);
        assert_eq!(align.roll_sigma_deg, 0.0);
    }

    fn handle_with_prior(epoch_s: f64, latency_s: f64) -> *mut SensorFusionFfi {
        use sensor_fusion::navigation::NominalState;
        use sensor_fusion::navigation::covariance::Udu;
        use sensor_fusion::navigation::geodetic::{self, Car, Ecef, Rotation, Sensor, Vector3};
        let mut config = sensor_fusion::Config::default();
        config.timing.buffer_latency_s = latency_s;
        config.constraints.rear_axle = false;
        config.constraints.gyro_turn = false;
        let q_cs = Rotation::<Car, Sensor>::new([0.8, 0.0, 0.0, 0.6]).unwrap();
        let q_en = geodetic::ned_to_ecef(0.0, 0.0).unwrap();
        let q_ec = Rotation::<Ecef, Car>::from_quaternion(q_en.quaternion()).unwrap();
        let state = NominalState {
            x_e: geodetic::geodetic_to_ecef(0.0, 0.0, 15.0).unwrap(),
            v_e: q_en * Vector3::new(6.0, 1.0, -0.2),
            q_es: q_ec.compose(&q_cs),
            b_f: Vector3::new(0.01, -0.02, 0.03),
            b_omega: Vector3::new(0.001, -0.002, 0.003),
            q_cs,
            delay_s: 0.0,
            height_m: 0.8,
            rear_distance_m: 1.2,
        };
        let prior = Udu::from_diagonal(Vector::from_array([0.001; 21])).unwrap();
        let fusion = SensorFusion::from_prior(config, state, prior, epoch_s).unwrap();
        Box::into_raw(Box::new(SensorFusionFfi::new(fusion)))
    }

    #[test]
    fn initialization_profile_accepts_an_explicit_heading_and_rejects_nonfinite_input() {
        let mut profile = SensorFusionFfiInitialization {
            heading_is_known: true,
            heading_prior_rad: 0.7,
            ..SensorFusionFfiInitialization::default()
        };
        let handle = sensor_fusion_create_navigation(profile);
        assert!(!handle.is_null());
        assert_eq!(
            unsafe { &*handle }
                .inner
                .config()
                .initialization
                .heading_prior_rad,
            Some(0.7)
        );
        profile.heading_prior_rad = f32::NAN;
        assert!(sensor_fusion_create_navigation(profile).is_null());
        assert!(!unsafe { sensor_fusion_reset_navigation(handle, profile) });
        assert_eq!(
            unsafe { &*handle }
                .inner
                .config()
                .initialization
                .heading_prior_rad,
            Some(0.7)
        );
        unsafe { sensor_fusion_destroy(handle) };
    }

    #[test]
    fn horizontal_receiver_velocity_never_uses_the_absent_down_component() {
        let first = handle_with_prior(1000.0, 0.0);
        let second = handle_with_prior(1000.0, 0.0);
        for (handle, down) in [(first, 0.0), (second, f32::NAN)] {
            let fix = SensorFusionFfiGnssObservation {
                t_s: 1000.005,
                lat_deg: 0.0,
                lon_deg: 0.0,
                height_m: 15.8,
                velocity_ned_mps: [6.0, 1.0, down],
                position_std_m: [1.0; 3],
                velocity_covariance_ned: [0.25, 0.05, 0.0, 0.05, 0.5, 0.0, 0.0, 0.0, 0.0],
                velocity_mode: SENSOR_FUSION_VELOCITY_HORIZONTAL,
                heading_rad: 0.0,
                heading_is_valid: false,
            };
            assert!(!unsafe { sensor_fusion_process_gnss_observation(handle, fix) }.input_error);
            assert!(
                !unsafe {
                    sensor_fusion_process_imu(handle, 1000.01, 0.0, 0.0, -9.8, 0.0, 0.0, 0.0)
                }
                .input_error
            );
        }
        let first_filter = unsafe { &*first }.inner.navigation().unwrap();
        let second_filter = unsafe { &*second }.inner.navigation().unwrap();
        assert_eq!(first_filter.state(), second_filter.state());
        assert_eq!(
            first_filter.covariance().to_covariance(),
            second_filter.covariance().to_covariance()
        );
        unsafe {
            sensor_fusion_destroy(first);
            sensor_fusion_destroy(second);
        }
    }

    #[test]
    fn manual_mount_is_configuration_until_a_complete_navigation_prior_exists() {
        let handle = sensor_fusion_create_navigation_manual(0.5, 0.5, 0.5, 0.5);
        assert!(!handle.is_null());
        let status = unsafe { sensor_fusion_snapshot_status(handle) };
        assert!(!status.mount_ready);
        assert!(!status.navigation_usable);
        assert!(!status.mount_q_cs_valid);
        assert!(!status.input_error);
        assert!(matches!(
            unsafe { &*handle }.inner.config().initialization.mount_mode,
            sensor_fusion::MountMode::Manual(q) if q.quaternion().into_array() == [0.5, 0.5, 0.5, 0.5]
        ));

        // A known installation rotation and a heading still do not supply the
        // independent gravity window needed for navigation attitude.
        let update = unsafe {
            sensor_fusion_process_gnss(
                handle, 1.0, 37.3318, -122.0312, 15.0, 6.0, 0.0, 0.0, 1.0, 1.0, 1.5, 0.2, 0.2, 0.2,
                0.0, true,
            )
        };
        assert!(!update.input_error);
        assert!(!update.navigation_started);
        let mut snapshot = SensorFusionFfiNavigationSnapshot::default();
        assert!(!unsafe { sensor_fusion_snapshot_navigation(handle, &mut snapshot) });
        let mut progress = SensorFusionFfiAlignProgress::default();
        assert!(!unsafe { sensor_fusion_snapshot_align_progress(handle, &mut progress) });
        assert!(!progress.valid);

        assert!(!unsafe { sensor_fusion_reset_navigation_manual(handle, 0.0, 0.0, 0.0, 0.0) });
        assert!(matches!(
            unsafe { &*handle }.inner.config().initialization.mount_mode,
            sensor_fusion::MountMode::Manual(q) if q.quaternion().into_array() == [0.5, 0.5, 0.5, 0.5]
        ));
        unsafe { sensor_fusion_reset_navigation_auto(handle) };
        assert!(matches!(
            unsafe { &*handle }.inner.config().initialization.mount_mode,
            sensor_fusion::MountMode::Auto
        ));
        assert!(unsafe { sensor_fusion_reset_navigation_manual(handle, 1.0, 0.0, 0.0, 0.0) });
        assert!(!unsafe { sensor_fusion_snapshot_status(handle) }.navigation_started);
        unsafe { sensor_fusion_destroy(handle) };
        assert!(sensor_fusion_create_navigation_manual(0.0, 0.0, 0.0, 0.0).is_null());
    }

    #[test]
    fn snapshot_maps_the_complete_navigation_prior_and_sensor_to_car_rotation() {
        let epoch = 1_000_000_000.001;
        let handle = handle_with_prior(epoch, 0.0);
        let mut snapshot = SensorFusionFfiNavigationSnapshot::default();
        assert!(unsafe { sensor_fusion_snapshot_navigation(handle, &mut snapshot) });
        assert_eq!(snapshot.epoch_s, epoch);
        assert_eq!(
            [
                snapshot.q_cs0,
                snapshot.q_cs1,
                snapshot.q_cs2,
                snapshot.q_cs3
            ],
            [0.8, 0.0, 0.0, 0.6]
        );
        let sensor_attitude = [
            snapshot.q_ns0,
            snapshot.q_ns1,
            snapshot.q_ns2,
            snapshot.q_ns3,
        ];
        for (got, expected) in sensor_attitude.into_iter().zip([0.8, 0.0, 0.0, 0.6]) {
            assert!((got - expected).abs() < 2e-6);
        }
        assert!((snapshot.q_nc0.abs() - 1.0).abs() < 2e-6);
        assert!(snapshot.q_nc1.abs() + snapshot.q_nc2.abs() + snapshot.q_nc3.abs() < 2e-6);
        assert!((snapshot.vel_n_mps - 6.0).abs() < 2e-6);
        assert!((snapshot.vel_e_mps - 1.0).abs() < 2e-6);
        assert!((snapshot.vel_d_mps + 0.2).abs() < 2e-6);
        assert_eq!(
            [snapshot.pos_n_m, snapshot.pos_e_m, snapshot.pos_d_m],
            [0.0; 3]
        );
        assert_eq!(
            [
                snapshot.gyro_correction_x_radps,
                snapshot.gyro_correction_y_radps,
                snapshot.gyro_correction_z_radps
            ],
            [0.001, -0.002, 0.003]
        );
        assert_eq!(
            [
                snapshot.accelerometer_correction_x_mps2,
                snapshot.accelerometer_correction_y_mps2,
                snapshot.accelerometer_correction_z_mps2
            ],
            [0.01, -0.02, 0.03]
        );
        assert!(snapshot.position_lla_valid);
        assert!(snapshot.lat_deg.abs() < 1e-9 && snapshot.lon_deg.abs() < 1e-9);
        assert!((snapshot.height_m - 15.0).abs() < 1e-6);
        let mut progress = SensorFusionFfiAlignProgress::default();
        assert!(unsafe { sensor_fusion_snapshot_align_progress(handle, &mut progress) });
        assert!(progress.valid);
        assert!(!progress.coarse_ready);
        assert!(progress.progress.is_nan());
        assert!((progress.roll_sigma_deg - 0.001_f32.sqrt().to_degrees()).abs() < 1e-5);
        unsafe { sensor_fusion_destroy(handle) };
    }

    #[test]
    fn ffi_reports_invalid_inputs_without_changing_the_navigation_prior() {
        let handle = handle_with_prior(1000.0, 0.0);
        let before = unsafe { &*handle }
            .inner
            .navigation()
            .unwrap()
            .state()
            .to_array();
        let rejected =
            unsafe { sensor_fusion_process_imu(handle, f64::NAN, 0.0, 0.0, -9.8, 0.0, 0.0, 0.0) };
        assert!(rejected.input_error);
        assert!(unsafe { sensor_fusion_snapshot_status(handle) }.input_error);
        assert_eq!(
            unsafe { &*handle }
                .inner
                .navigation()
                .unwrap()
                .state()
                .to_array(),
            before
        );
        assert!(!unsafe { sensor_fusion_reset_navigation_manual(handle, 0.0, 0.0, 0.0, 0.0) });
        assert_eq!(
            unsafe { &*handle }
                .inner
                .navigation()
                .unwrap()
                .state()
                .to_array(),
            before
        );
        let accepted =
            unsafe { sensor_fusion_process_imu(handle, 1000.001, 0.0, 0.0, -9.8, 0.0, 0.0, 0.0) };
        assert!(!accepted.input_error);
        assert!(!unsafe { sensor_fusion_snapshot_status(handle) }.input_error);
        unsafe { sensor_fusion_destroy(handle) };
    }

    #[test]
    fn ffi_retains_fractional_epochs_and_reports_the_fixed_lag_state_epoch() {
        let start = 1_000_000_000.0;
        let handle = handle_with_prior(start, 0.1);
        for step in 1..=2 {
            let accepted = unsafe {
                sensor_fusion_process_imu(
                    handle,
                    start + f64::from(step) * 0.001,
                    0.0,
                    0.0,
                    -9.8,
                    0.0,
                    0.0,
                    0.0,
                )
            };
            assert!(!accepted.input_error);
        }
        let mut snapshot = SensorFusionFfiNavigationSnapshot::default();
        assert!(unsafe { sensor_fusion_snapshot_navigation(handle, &mut snapshot) });
        assert_eq!(snapshot.epoch_s, start);
        let flushed = unsafe { sensor_fusion_end_trip(handle) };
        assert!(!flushed.input_error);
        assert!(unsafe { sensor_fusion_snapshot_navigation(handle, &mut snapshot) });
        assert_eq!(snapshot.epoch_s, start + 0.002);
        let before = unsafe { &*handle }
            .inner
            .navigation()
            .unwrap()
            .state()
            .to_array();
        assert!(!unsafe { sensor_fusion_end_trip(handle) }.input_error);
        assert_eq!(
            unsafe { &*handle }
                .inner
                .navigation()
                .unwrap()
                .state()
                .to_array(),
            before
        );
        unsafe { sensor_fusion_destroy(handle) };
    }

    #[test]
    fn ffi_reports_an_imu_gap_and_preserves_the_last_valid_snapshot() {
        let handle = handle_with_prior(1000.0, 0.0);
        assert!(
            !unsafe { sensor_fusion_process_imu(handle, 1000.01, 0.0, 0.0, -9.8, 0.0, 0.0, 0.0) }
                .input_error
        );
        let before = unsafe { &*handle }
            .inner
            .navigation()
            .unwrap()
            .state()
            .to_array();
        let gap =
            unsafe { sensor_fusion_process_imu(handle, 4000.0, 0.0, 0.0, -9.8, 0.0, 0.0, 0.0) };
        assert!(gap.input_error);
        assert!(!gap.navigation_usable);
        assert_eq!(gap.state, SENSOR_FUSION_STATE_AWAITING_GNSS_RESEED);
        assert_eq!(
            unsafe { &*handle }
                .inner
                .navigation()
                .unwrap()
                .state()
                .to_array(),
            before
        );
        let mut snapshot = SensorFusionFfiNavigationSnapshot::default();
        assert!(unsafe { sensor_fusion_snapshot_navigation(handle, &mut snapshot) });
        assert_eq!(snapshot.epoch_s, 1000.01);
        unsafe { sensor_fusion_destroy(handle) };
    }

    #[test]
    fn road_event_motion_ffi_emits_reverse_from_road_events_crate() {
        let handle = sensor_fusion_create_navigation_auto();
        assert!(!handle.is_null());

        let mut out = [SensorFusionFfiRoadEvent::default(); 4];
        let mut total = 0;
        for i in 0..25 {
            let count = unsafe {
                sensor_fusion_process_road_event_motion(
                    handle,
                    i as f32 * 0.1,
                    -0.8,
                    0.8,
                    0.0,
                    true,
                    0.0,
                    false,
                    0.0,
                    false,
                    0.0,
                    false,
                    0.0,
                    false,
                    out.as_mut_ptr(),
                    out.len(),
                )
            };
            total += count;
        }
        for i in 25..35 {
            let count = unsafe {
                sensor_fusion_process_road_event_motion(
                    handle,
                    i as f32 * 0.1,
                    0.0,
                    0.0,
                    0.0,
                    true,
                    0.0,
                    false,
                    0.0,
                    false,
                    0.0,
                    false,
                    0.0,
                    false,
                    out.as_mut_ptr(),
                    out.len(),
                )
            };
            total += count;
        }

        assert!(total > 0);
        assert_eq!(out[0].kind, ROAD_EVENT_REVERSE);
        assert!(out[0].duration_s >= 1.0);

        let mut trip = SensorFusionFfiTripSummary::default();
        assert!(unsafe { sensor_fusion_snapshot_trip_summary(handle, &mut trip) });
        assert!(trip.sample_count > 0);
        assert!(trip.distance_m > 0.0);
        assert!(trip.reverse_distance_m > 0.0);
        assert!(trip.reverse_events > 0);

        unsafe {
            sensor_fusion_destroy(handle);
        }
    }

    #[test]
    fn harsh_behavior_preset_ffi_rejects_unknown_values() {
        let handle = sensor_fusion_create_navigation_auto();
        assert!(!handle.is_null());

        assert!(unsafe {
            sensor_fusion_set_harsh_behavior_preset(handle, SENSOR_FUSION_HARSH_BEHAVIOR_SENSITIVE)
        });
        assert!(!unsafe { sensor_fusion_set_harsh_behavior_preset(handle, 99) });

        unsafe {
            sensor_fusion_destroy(handle);
        }
    }

    #[test]
    fn harsh_behavior_preset_ffi_changes_cornering_sensitivity_and_trip_counts() {
        let balanced = sensor_fusion_create_navigation_auto();
        let sensitive = sensor_fusion_create_navigation_auto();
        assert!(!balanced.is_null());
        assert!(!sensitive.is_null());
        assert!(unsafe {
            sensor_fusion_set_harsh_behavior_preset(
                sensitive,
                SENSOR_FUSION_HARSH_BEHAVIOR_SENSITIVE,
            )
        });

        let balanced_events = feed_corner_ramp(balanced, 2.7);
        let sensitive_events = feed_corner_ramp(sensitive, 2.7);

        assert_eq!(balanced_events, 0);
        assert!(sensitive_events > 0);
        let mut trip = SensorFusionFfiTripSummary::default();
        assert!(unsafe { sensor_fusion_snapshot_trip_summary(sensitive, &mut trip) });
        assert_eq!(trip.harsh_cornering_events, 1);
        assert_eq!(trip.harsh_acceleration_events, 0);
        assert_eq!(trip.harsh_braking_events, 0);

        unsafe {
            sensor_fusion_destroy(balanced);
            sensor_fusion_destroy(sensitive);
        }
    }

    fn feed_corner_ramp(handle: *mut SensorFusionFfi, peak_lateral_accel_mps2: f32) -> usize {
        let mut out = [SensorFusionFfiRoadEvent::default(); 4];
        let mut events = 0;
        for i in 0..220 {
            let t = i as f32 * 0.02;
            let lateral_accel_mps2 = if t < 1.0 {
                0.0
            } else if t < 1.22 {
                peak_lateral_accel_mps2 * (t - 1.0) / 0.22
            } else if t <= 2.2 {
                peak_lateral_accel_mps2
            } else {
                0.0
            };
            let count = unsafe {
                sensor_fusion_process_road_event_motion(
                    handle,
                    t,
                    12.0,
                    12.0,
                    0.0,
                    true,
                    0.0,
                    false,
                    0.0,
                    false,
                    lateral_accel_mps2,
                    true,
                    0.0,
                    false,
                    out.as_mut_ptr(),
                    out.len(),
                )
            };
            events += count;
            for event in out.iter().take(count) {
                assert_eq!(event.kind, ROAD_EVENT_HARSH_CORNERING);
                assert!(event.value >= peak_lateral_accel_mps2 * 0.8);
            }
        }
        events
    }
}

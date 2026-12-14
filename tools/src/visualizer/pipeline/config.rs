//! Serializable physical profiles for replay; one conversion creates the runtime.
use anyhow::{Result, anyhow};
use core::num::NonZeroU16;
use road_events::HarshBehaviorPreset;
use sensor_fusion::navigation::SpectralDensity;
use sensor_fusion::{Config, InitialTravelDirection, MountMode, SensorFusion};
use stack_algebra::robotics::{Rotation, Vector3};
use stack_algebra::{Matrix, Vector};

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NoiseProfile {
    /// Covariance intensities, never per-sample variances.
    pub imu: [[f32; 6]; 6],
    pub bias_clock: [[f32; 7]; 7],
    pub rear_axle: [[f32; 2]; 2],
    pub gyro_turn: [[f32; 2]; 2],
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InitializationProfile {
    /// OAN local error ordering, SI standard deviations.
    pub prior_std: [f32; 21],
    pub gravity_duration_s: f32,
    pub stationary_gyro_change_gate: f32,
    /// Local car-yaw prior, radians clockwise from true north.
    pub heading_prior_rad: Option<f32>,
    pub motion_yaw_sigma_rad: f32,
    pub motion_window_max_s: f32,
    pub initial_motion_forward: bool,
    pub gravity_residual_std_mps2: f32,
    pub minimum_turn_angle_rad: f32,
    pub delay_s: f32,
    pub antenna_height_m: f32,
    pub rear_axle_distance_m: f32,
    pub coarse_tilt_sigma_rad: f32,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ConstraintProfile {
    pub rear_axle: bool,
    pub gyro_turn: bool,
    pub min_turn_rate_radps: f32,
    pub turn_qualification_s: f32,
    pub turn_confidence_sigma: f32,
}

/// Editable replay profile. Unshown initialization/health checks retain the
/// common runtime profile; no caller-side IMU filtering or decimation is added.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FusionTuningConfig {
    pub noise: NoiseProfile,
    pub initialization: InitializationProfile,
    pub constraints: ConstraintProfile,
    /// Raw IMU intervals per accumulated pseudo-measurement correction.
    #[serde(default = "default_pseudo_measurement_stride")]
    pub pseudo_measurement_stride: u16,
    pub buffer_latency_s: f64,
    pub max_interval_s: f32,
    pub antenna_fixed_car: [f32; 3],
    pub rear_fixed_car: [f32; 3],
    pub harsh_behavior_preset: HarshBehaviorPreset,
}

/// Profiles saved before cadence was configurable updated on every IMU interval.
fn default_pseudo_measurement_stride() -> u16 {
    1
}

impl Default for FusionTuningConfig {
    fn default() -> Self {
        let config = Config::default();
        let initial = config.initialization;
        Self {
            noise: NoiseProfile {
                imu: config.filter.noise.imu.intensity().to_rows(),
                bias_clock: config.filter.noise.bias_clock.intensity().to_rows(),
                rear_axle: config.filter.noise.rear_axle.intensity().to_rows(),
                gyro_turn: config.filter.noise.gyro_turn.intensity().to_rows(),
            },
            initialization: InitializationProfile {
                prior_std: initial.prior_std.into_array(),
                gravity_duration_s: initial.gravity_duration_s,
                stationary_gyro_change_gate: initial.stationary_gyro_change_gate,
                heading_prior_rad: initial.heading_prior_rad,
                motion_yaw_sigma_rad: initial.motion_yaw_sigma_rad,
                motion_window_max_s: initial.motion_window_max_s,
                initial_motion_forward: initial.initial_travel_direction
                    == InitialTravelDirection::Forward,
                gravity_residual_std_mps2: initial.gravity_residual_std_mps2,
                minimum_turn_angle_rad: initial.minimum_turn_angle_rad,
                delay_s: initial.delay_s,
                antenna_height_m: initial.antenna_height_m,
                rear_axle_distance_m: initial.rear_axle_distance_m,
                coarse_tilt_sigma_rad: initial.coarse_tilt_sigma_rad,
            },
            constraints: ConstraintProfile {
                rear_axle: config.constraints.rear_axle,
                gyro_turn: config.constraints.gyro_turn,
                min_turn_rate_radps: config.constraints.min_turn_rate_radps,
                turn_qualification_s: config.constraints.turn_qualification_s,
                turn_confidence_sigma: config.constraints.turn_confidence_sigma,
            },
            pseudo_measurement_stride: config.filter.pseudo_measurement_stride.get(),
            buffer_latency_s: config.timing.buffer_latency_s,
            max_interval_s: config.filter.max_interval_s,
            antenna_fixed_car: config.filter.geometry.antenna_fixed_car.into_array(),
            rear_fixed_car: config.filter.geometry.rear_fixed_car.into_array(),
            harsh_behavior_preset: HarshBehaviorPreset::Balanced,
        }
    }
}

impl FusionTuningConfig {
    /// Convert physical units exactly once; configuration is then immutable.
    pub fn runtime_config(self, mount_q_cs: Option<[f32; 4]>) -> Result<Config> {
        let mut config = Config::default();
        let failure = |error| anyhow!("invalid navigation noise profile: {error:?}");
        config.filter.noise.imu =
            SpectralDensity::correlated(Matrix::from_rows(self.noise.imu)).map_err(failure)?;
        config.filter.noise.bias_clock =
            SpectralDensity::correlated(Matrix::from_rows(self.noise.bias_clock))
                .map_err(failure)?;
        config.filter.noise.rear_axle =
            SpectralDensity::correlated(Matrix::from_rows(self.noise.rear_axle))
                .map_err(failure)?;
        config.filter.noise.gyro_turn =
            SpectralDensity::correlated(Matrix::from_rows(self.noise.gyro_turn))
                .map_err(failure)?;
        config.filter.max_interval_s = self.max_interval_s;
        config.filter.pseudo_measurement_stride =
            NonZeroU16::new(self.pseudo_measurement_stride)
                .ok_or_else(|| anyhow!("pseudo update stride must be at least one IMU interval"))?;
        config.filter.geometry.antenna_fixed_car = Vector3::from_array(self.antenna_fixed_car);
        config.filter.geometry.rear_fixed_car = Vector3::from_array(self.rear_fixed_car);
        config.initialization.prior_std = Vector::from_array(self.initialization.prior_std);
        config.initialization.gravity_duration_s = self.initialization.gravity_duration_s;
        config.initialization.stationary_gyro_change_gate =
            self.initialization.stationary_gyro_change_gate;
        config.initialization.heading_prior_rad = self.initialization.heading_prior_rad;
        config.initialization.motion_yaw_sigma_rad = self.initialization.motion_yaw_sigma_rad;
        config.initialization.motion_window_max_s = self.initialization.motion_window_max_s;
        config.initialization.initial_travel_direction =
            if self.initialization.initial_motion_forward {
                InitialTravelDirection::Forward
            } else {
                InitialTravelDirection::Reverse
            };
        config.initialization.gravity_residual_std_mps2 =
            self.initialization.gravity_residual_std_mps2;
        config.initialization.minimum_turn_angle_rad = self.initialization.minimum_turn_angle_rad;
        config.initialization.delay_s = self.initialization.delay_s;
        config.initialization.antenna_height_m = self.initialization.antenna_height_m;
        config.initialization.rear_axle_distance_m = self.initialization.rear_axle_distance_m;
        config.initialization.coarse_tilt_sigma_rad = self.initialization.coarse_tilt_sigma_rad;
        config.initialization.mount_mode = match mount_q_cs {
            Some(q) => MountMode::Manual(
                Rotation::new(q).ok_or_else(|| anyhow!("invalid mounting quaternion"))?,
            ),
            None => MountMode::Auto,
        };
        config.timing.buffer_latency_s = self.buffer_latency_s;
        config.constraints.rear_axle = self.constraints.rear_axle;
        config.constraints.gyro_turn = self.constraints.gyro_turn;
        config.constraints.min_turn_rate_radps = self.constraints.min_turn_rate_radps;
        config.constraints.turn_qualification_s = self.constraints.turn_qualification_s;
        config.constraints.turn_confidence_sigma = self.constraints.turn_confidence_sigma;
        Ok(config)
    }

    pub fn create_filter(self, mount_q_cs: Option<[f32; 4]>) -> Result<SensorFusion> {
        SensorFusion::with_config(self.runtime_config(mount_q_cs)?)
            .map_err(|error| anyhow!("invalid navigation configuration: {error:?}"))
    }
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GnssOutageConfig {
    pub count: usize,
    pub duration_s: f64,
    pub seed: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serialized_profile_retains_physical_noise_and_geometry() {
        let mut profile = FusionTuningConfig {
            pseudo_measurement_stride: 10,
            ..FusionTuningConfig::default()
        };
        profile.initialization.antenna_height_m = 1.2;
        profile.initialization.delay_s = 0.025;
        profile.initialization.heading_prior_rad = Some(0.7);
        profile.initialization.stationary_gyro_change_gate = 12.5;
        profile.noise.imu[0][0] = 4e-5;
        let serialized = serde_json::to_string(&profile).unwrap();
        let restored: FusionTuningConfig = serde_json::from_str(&serialized).unwrap();
        let config = restored.runtime_config(None).unwrap();
        assert_eq!(config.filter.noise.imu.intensity()[(0, 0)], 4e-5);
        assert_eq!(config.filter.pseudo_measurement_stride.get(), 10);
        assert_eq!(config.initialization.antenna_height_m, 1.2);
        assert_eq!(config.initialization.delay_s, 0.025);
        assert_eq!(config.initialization.heading_prior_rad, Some(0.7));
        assert_eq!(config.initialization.stationary_gyro_change_gate, 12.5);
    }

    #[test]
    fn older_profiles_keep_per_interval_pseudo_updates() {
        let mut value = serde_json::to_value(FusionTuningConfig::default()).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .remove("pseudoMeasurementStride");
        let restored: FusionTuningConfig = serde_json::from_value(value).unwrap();
        assert_eq!(
            restored
                .runtime_config(None)
                .unwrap()
                .filter
                .pseudo_measurement_stride
                .get(),
            1
        );
    }

    #[test]
    fn zero_pseudo_update_stride_is_rejected() {
        let profile = FusionTuningConfig {
            pseudo_measurement_stride: 0,
            ..Default::default()
        };
        assert!(profile.runtime_config(None).is_err());
    }

    #[test]
    fn invalid_noise_is_reported_instead_of_replaced_by_defaults() {
        let mut profile = FusionTuningConfig::default();
        profile.noise.gyro_turn[0][0] = -1.0;
        assert!(profile.create_filter(None).is_err());
    }
}
